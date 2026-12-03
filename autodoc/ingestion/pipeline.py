"""Ingestion service: PDF -> pages -> chunks -> BGE-M3 vectors -> Qdrant.

Re-indexing is idempotent: the document's previous points are deleted before
the new ones are written, and point ids are deterministic (document, page,
content hash), so running the pipeline twice yields the same index without
duplicate chunks.
"""

from __future__ import annotations

import hashlib
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import yaml

from autodoc.config import Settings, get_settings, resolve_project_path, to_project_path
from autodoc.embeddings import Embedder
from autodoc.ingestion.chunker import chunk_document, embedding_text
from autodoc.ingestion.pdf_extractor import extract_pdf
from autodoc.registry import DocumentRegistry
from autodoc.schemas import DocumentMetadata, DocumentRecord, DocumentStatus
from autodoc.vectorstore import QdrantStore

log = logging.getLogger(__name__)


@dataclass
class IngestReport:
    document_id: str
    pages: int
    chunks: int
    ocr_pages: int
    ocr_skipped_pages: int
    seconds: float


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class IngestionService:
    def __init__(self, registry: DocumentRegistry, store: QdrantStore, embedder: Embedder,
                 settings: Settings | None = None):
        self.registry = registry
        self.store = store
        self.embedder = embedder
        self.settings = settings or get_settings()

    def register(self, pdf_path: Path, meta: DocumentMetadata) -> DocumentRecord:
        if not pdf_path.exists():
            raise FileNotFoundError(pdf_path)
        rec = DocumentRecord(
            **meta.model_dump(),
            file_name=to_project_path(pdf_path),
            file_sha256=sha256_file(pdf_path),
            status=DocumentStatus.uploaded,
        )
        existing = self.registry.get(meta.document_id)
        if existing is not None and existing.file_sha256 == rec.file_sha256:
            # same file: keep the indexing state so an unchanged manual is not re-embedded
            keep = {"chunk_count", "status", "page_count", "index_version", "ocr_pages", "ocr_skipped_pages",
                    "error", "figure_count", "picto_count"}
            rec = rec.model_copy(update={k: getattr(existing, k) for k in keep if hasattr(existing, k)})
        elif existing is not None:
            rec = rec.model_copy(update={"page_count": existing.page_count})
        return self.registry.upsert(rec)

    def ingest(self, document_id: str, *, force: bool = False) -> IngestReport:
        rec = self.registry.get(document_id)
        if rec is None:
            raise KeyError(document_id)
        path = resolve_project_path(rec.file_name)
        if (not force and rec.status == DocumentStatus.indexed
                and rec.file_sha256 == sha256_file(path)
                and rec.index_version == self.settings.index_version
                and self.store.count(document_id) == rec.chunk_count > 0):
            log.info("%s already indexed, skipping (use force to re-index)", document_id)
            return IngestReport(document_id, rec.page_count or 0, rec.chunk_count, rec.ocr_pages,
                                rec.ocr_skipped_pages, 0.0)

        t0 = time.perf_counter()
        self.registry.set_status(document_id, DocumentStatus.indexing, error=None)
        try:
            pages = extract_pdf(
                path,
                ocr_enabled=self.settings.ocr_enabled,
                ocr_language=self.settings.ocr_language,
                ocr_min_text_chars=self.settings.ocr_min_text_chars,
            )
            meta = DocumentMetadata(**rec.model_dump(include=set(DocumentMetadata.model_fields)))
            chunks = chunk_document(
                pages, meta,
                target_chars=self.settings.chunk_target_chars,
                max_chars=self.settings.chunk_max_chars,
                min_chars=self.settings.chunk_min_chars,
            )
            if not chunks:
                raise ValueError("no text could be extracted from this PDF")
            log.info("%s: %d pages -> %d chunks, embedding...", document_id, len(pages), len(chunks))
            vectors: list[list[float]] = []
            step = 256
            for i in range(0, len(chunks), step):
                vectors += self.embedder.embed_documents([embedding_text(c) for c in chunks[i:i + step]])
                log.info("%s: embedded %d/%d", document_id, min(i + step, len(chunks)), len(chunks))
            self.store.delete_document(document_id)
            self.store.upsert(chunks, vectors)
            ocr_pages = sum(p.ocr for p in pages)
            ocr_skipped = sum(p.ocr_skipped for p in pages)
            self.registry.set_status(
                document_id, DocumentStatus.indexed,
                page_count=len(pages), chunk_count=len(chunks), ocr_pages=ocr_pages,
                ocr_skipped_pages=ocr_skipped, index_version=self.settings.index_version, error=None,
            )
            return IngestReport(document_id, len(pages), len(chunks), ocr_pages, ocr_skipped,
                                round(time.perf_counter() - t0, 1))
        except Exception as exc:
            log.exception("ingestion of %s failed", document_id)
            self.registry.set_status(document_id, DocumentStatus.failed, error=str(exc)[:500])
            raise

    def delete(self, document_id: str, *, remove_file: bool = False) -> bool:
        rec = self.registry.get(document_id)
        if rec is None:
            return False
        self.store.delete_document(document_id)
        self.registry.delete(document_id)
        if remove_file:
            p = resolve_project_path(rec.file_name)
            # Only files uploaded through the API are removed, never the reference corpus.
            if p.exists() and self.settings.uploads_dir.resolve() in p.resolve().parents:
                p.unlink()
        return True


def load_manifest(path: Path, manuals_dir: Path) -> list[tuple[Path, DocumentMetadata]]:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    out = []
    for entry in data.get("manuals", []):
        entry = dict(entry)
        file = manuals_dir / entry.pop("file")
        out.append((file, DocumentMetadata(**entry)))
    return out
