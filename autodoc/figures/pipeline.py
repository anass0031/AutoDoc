"""Visual ingestion: PDF -> figures & pictograms -> object store + CLIP/caption index.

Idempotent like the text ingestion: the document's figure points and stored
images are replaced as a whole, point ids are deterministic.
"""

from __future__ import annotations

import io
import logging
import time
import uuid
from dataclasses import dataclass

from PIL import Image

from autodoc.config import Settings, get_settings, resolve_project_path
from autodoc.figures.extractor import extract_figures
from autodoc.figures.store import FigureStore
from autodoc.ingestion.pdf_extractor import extract_pdf
from autodoc.registry import DocumentRegistry
from autodoc.schemas import Figure
from autodoc.storage import ObjectStore

log = logging.getLogger(__name__)
_NS = uuid.UUID("2b6f4f8e-0f7a-4f0e-9a43-6c1f7c1b9e21")


@dataclass
class FigureReport:
    document_id: str
    figures: int
    pictos: int
    with_caption: int
    seconds: float


def figure_text(f: Figure) -> str:
    """Text embedded for caption search (vehicle + section + caption)."""
    parts = [f"{f.vehicle_brand} {f.vehicle_model}", "pictogramme" if f.element_type == "picto" else "figure"]
    if f.caption:
        parts.append(f.caption)
    elif f.section:
        parts.append(f.section)
    return " — ".join(parts)


class FigureIngestionService:
    def __init__(self, registry: DocumentRegistry, store: FigureStore, objects: ObjectStore, clip, text_embedder,
                 settings: Settings | None = None):
        self.registry = registry
        self.store = store
        self.objects = objects
        self.clip = clip
        self.text_embedder = text_embedder
        self.settings = settings or get_settings()

    def ingest(self, document_id: str) -> FigureReport:
        rec = self.registry.get(document_id)
        if rec is None:
            raise KeyError(document_id)
        t0 = time.perf_counter()
        path = resolve_project_path(rec.file_name)
        s = self.settings
        extracted = extract_figures(path, min_side=s.figure_min_side_pt, picto_max_side=s.picto_max_side_pt,
                                    max_pixels=s.figure_max_pixels)
        # page-level context (section titles, printed page labels) for captions
        pages = {p.page_number: p for p in extract_pdf(path, ocr_enabled=False)}
        figures: list[Figure] = []
        images: list[Image.Image] = []
        self.objects.delete_prefix(document_id)
        for ex in extracted:
            page = pages.get(ex.page_number)
            section = next((b.title for b in (page.blocks if page else []) if b.title), None)
            element_id = f"{document_id}:p{ex.page_number}:i{ex.index}"
            key = f"{document_id}/p{ex.page_number:04d}_i{ex.index:02d}.png"
            self.objects.put(key, ex.png)
            figures.append(Figure(
                figure_id=str(uuid.uuid5(_NS, f"{document_id}|{element_id}|{ex.sha256}")),
                element_id=element_id, element_type=ex.element_type, source=ex.source,
                document_id=document_id, document_name=rec.document_name, document_version=rec.document_version,
                vehicle_brand=rec.vehicle_brand, vehicle_model=rec.vehicle_model, vehicle_tags=rec.vehicle_tags,
                vehicle_year=rec.vehicle_year, equipment_type=rec.equipment_type.value,
                access_permissions=rec.access_permissions, page_number=ex.page_number,
                printed_page=page.printed_page if page else None, bbox=ex.bbox, caption=ex.caption,
                section=section, image_key=key, width=ex.width, height=ex.height, image_sha256=ex.sha256,
            ))
            images.append(Image.open(io.BytesIO(ex.png)).convert("RGB"))
        log.info("%s: %d figures extracted, embedding (CLIP + captions)...", document_id, len(figures))
        image_vecs: list[list[float]] = []
        caption_vecs: list[list[float]] = []
        step = 128
        for i in range(0, len(figures), step):
            image_vecs += self.clip.embed_images(images[i:i + step])
            caption_vecs += self.text_embedder.embed_documents([figure_text(f) for f in figures[i:i + step]])
            log.info("%s: figures embedded %d/%d", document_id, min(i + step, len(figures)), len(figures))
        self.store.delete_document(document_id)
        self.store.upsert(figures, image_vecs, caption_vecs)
        pictos = sum(f.element_type == "picto" for f in figures)
        self.registry.set_status(document_id, rec.status, figure_count=len(figures), picto_count=pictos)
        return FigureReport(document_id, len(figures), pictos, sum(bool(f.caption) for f in figures),
                            round(time.perf_counter() - t0, 1))

    def delete(self, document_id: str) -> None:
        self.store.delete_document(document_id)
        self.objects.delete_prefix(document_id)
