"""Structure-aware chunking (EF-02).

Strategy
--------
* Chunks never cross a page boundary: each chunk cites exactly one page.
* A page is cut into *units* at section headings (bold leading lines such as
  "Témoin de pression d'huile"); units are then packed up to a target size so
  one chunk usually covers one warning light / one procedure.
* Units longer than the maximum size are split on sentence boundaries.
* The current heading is carried across pages so a chunk starting mid-section
  still knows its section.
* Each chunk keeps the union bbox of its blocks (for page highlighting) and a
  content hash (for de-duplication and idempotent re-indexing).
"""

from __future__ import annotations

import hashlib
import re
import uuid
from dataclasses import dataclass, field

from autodoc.ingestion.pdf_extractor import PICTO_MARKER, PageContent, TextBlock
from autodoc.schemas import Chunk, DocumentMetadata

_NAMESPACE = uuid.UUID("6f1c1d9e-7a4f-4c43-9a55-2a6c3c0d5a11")
_SENT_RE = re.compile(r"(?<=[.!?:;])\s+(?=[A-ZÀ-Ý«\[])")


@dataclass
class _Unit:
    title: str | None
    blocks: list[TextBlock] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n".join(b.text for b in self.blocks)

    @property
    def size(self) -> int:
        return sum(len(b.text) + 1 for b in self.blocks)


def content_hash(text: str) -> str:
    norm = re.sub(r"\s+", " ", text).strip().lower()
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def chunk_uuid(document_id: str, page: int, chash: str) -> str:
    return str(uuid.uuid5(_NAMESPACE, f"{document_id}|{page}|{chash}"))


def _union(boxes: list[tuple]) -> tuple[float, float, float, float]:
    return (
        round(min(b[0] for b in boxes), 2),
        round(min(b[1] for b in boxes), 2),
        round(max(b[2] for b in boxes), 2),
        round(max(b[3] for b in boxes), 2),
    )


def _is_noise(text: str) -> bool:
    t = text.replace(PICTO_MARKER, "").strip()
    return len(t) < 3 or t.isdigit()


def _page_units(page: PageContent) -> list[_Unit]:
    units: list[_Unit] = []
    current: _Unit | None = None
    for block in page.blocks:
        if _is_noise(block.text):
            continue
        starts_section = block.title is not None or block.is_heading
        if current is None or starts_section:
            current = _Unit(title=block.title or (block.text if block.is_heading else None))
            units.append(current)
        current.blocks.append(block)
    return units


def _split_long(text: str, max_chars: int) -> list[str]:
    sentences = _SENT_RE.split(text)
    parts: list[str] = []
    buf = ""
    for s in sentences:
        while len(s) > max_chars:  # pathological sentence: hard split on spaces
            cut = s.rfind(" ", 0, max_chars)
            cut = cut if cut > max_chars // 2 else max_chars
            if buf:
                parts.append(buf)
                buf = ""
            parts.append(s[:cut].strip())
            s = s[cut:].strip()
        if len(buf) + len(s) + 1 > max_chars and buf:
            parts.append(buf)
            buf = s
        else:
            buf = f"{buf} {s}".strip()
    if buf:
        parts.append(buf)
    return parts


def chunk_document(
    pages: list[PageContent],
    meta: DocumentMetadata,
    *,
    target_chars: int = 1200,
    max_chars: int = 1800,
    min_chars: int = 120,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    seen_hashes: set[str] = set()
    carried_section: str | None = None

    for page in pages:
        units = _page_units(page)
        # Pack units into groups of ~target size.
        groups: list[list[_Unit]] = []
        cur: list[_Unit] = []
        cur_size = 0
        for u in units:
            if cur and cur_size + u.size > target_chars:
                groups.append(cur)
                cur, cur_size = [], 0
            cur.append(u)
            cur_size += u.size
        if cur:
            groups.append(cur)
        # Merge a too-small trailing group into the previous one.
        if len(groups) > 1 and sum(u.size for u in groups[-1]) < min_chars:
            groups[-2].extend(groups.pop())

        counter = 0
        for group in groups:
            titles = list(dict.fromkeys(u.title for u in group if u.title))
            section = " · ".join(titles[:4]) if titles else carried_section
            text = "\n".join(u.text for u in group).strip()
            boxes = [b.bbox for u in group for b in u.blocks]
            pieces = [text] if len(text) <= max_chars else _split_long(text, max_chars)
            for piece in pieces:
                if len(piece.replace(PICTO_MARKER, "").strip()) < 20:
                    continue
                chash = content_hash(piece)
                if chash in seen_hashes:  # duplicate passage inside the same manual
                    continue
                seen_hashes.add(chash)
                counter += 1
                chunks.append(
                    Chunk(
                        chunk_id=chunk_uuid(meta.document_id, page.page_number, chash),
                        element_id=f"{meta.document_id}:p{page.page_number}:c{counter}",
                        document_id=meta.document_id,
                        document_name=meta.document_name,
                        document_version=meta.document_version,
                        vehicle_brand=meta.vehicle_brand,
                        vehicle_model=meta.vehicle_model,
                        vehicle_tags=meta.vehicle_tags,
                        vehicle_year=meta.vehicle_year,
                        equipment_type=meta.equipment_type.value,
                        access_permissions=meta.access_permissions,
                        page_number=page.page_number,
                        printed_page=page.printed_page,
                        section=section,
                        text=piece,
                        bbox=_union(boxes),
                        content_hash=chash,
                        ocr=page.ocr,
                    )
                )
            for u in group:
                if u.title:
                    carried_section = u.title
    return chunks


def embedding_text(chunk: Chunk) -> str:
    """Text actually embedded: a short context header + the passage."""
    head = f"{chunk.vehicle_brand} {chunk.vehicle_model}"
    if chunk.section:
        head += f" — {chunk.section}"
    return f"{head}\n{chunk.text}"
