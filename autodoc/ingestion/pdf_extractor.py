"""Text extraction from PDF manuals with PyMuPDF (EF-01, EF-03).

Each page is turned into an ordered list of text blocks with their bounding
boxes, so chunks can be traced back to an exact position on the page (EF-16).

Pictogram handling (EF-03): Dacia/Renault manuals draw warning-light symbols
either with dedicated symbol fonts (``NuN-*``, ``NuP-*``: glyphs mapped to the
Unicode Private Use Area) or as small inline images. Both are replaced by the
marker ``[pictogramme]`` so the text stays readable and the embedding is not
polluted by meaningless code points.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

from autodoc.ingestion import ocr

log = logging.getLogger(__name__)

PICTO_MARKER = "[pictogramme]"

# Fonts whose glyphs are pictograms, not text.
PICTO_FONT_PREFIXES = ("NuN-", "NuP-")
# Fonts that carry nothing useful for retrieval (barcodes).
DROP_FONT_PREFIXES = ("Free3of9",)
# Inline images smaller than this (points) are treated as pictograms.
PICTO_IMAGE_MAX_SIDE = 45.0

_PUA_RE = re.compile("[-]+")
_CHAR_MAP = str.maketrans(
    {
        "‑": "-",   # non-breaking hyphen
        "­": "",    # soft hyphen
        "\U0001F87A": "→",  # wide-headed arrow used for "see page"
        " ": " ",
        " ": " ",
    }
)
_WS_RE = re.compile(r"[ \t]+")
_MULTI_PICTO_RE = re.compile(r"(?:\[pictogramme\]\s*){2,}")

# Printed page labels, e.g. "110 - Faites connaissance avec votre véhicule",
# "Conseils pratiques - 299" or Dokker-style "1.56".
_LABEL_PATTERNS = (
    re.compile(r"^(\d{1,3})\s+-\s+\S.{2,60}$"),
    re.compile(r"^\S.{2,60}\s+-\s+(\d{1,3})$"),
    re.compile(r"^(\d{1,2}\.\d{1,3})$"),
)


@dataclass
class TextBlock:
    text: str
    bbox: tuple[float, float, float, float]
    is_heading: bool = False
    title: str | None = None  # leading bold run of the block (section heading)


@dataclass
class PageContent:
    page_number: int  # 1-based
    blocks: list[TextBlock] = field(default_factory=list)
    printed_page: str | None = None
    ocr: bool = False
    ocr_skipped: bool = False
    width: float = 0.0
    height: float = 0.0

    @property
    def text(self) -> str:
        return "\n".join(b.text for b in self.blocks)


def clean_text(text: str) -> str:
    """Normalise special characters and collapse pictogram code points."""
    text = text.translate(_CHAR_MAP)
    text = _PUA_RE.sub(f" {PICTO_MARKER} ", text)
    text = _WS_RE.sub(" ", text)
    text = _MULTI_PICTO_RE.sub(f"{PICTO_MARKER} ", text)
    return text.strip()


def _span_text(span: dict) -> str:
    font = span.get("font", "")
    raw = span.get("text", "")
    if font.startswith(DROP_FONT_PREFIXES):
        return ""
    if font.startswith(PICTO_FONT_PREFIXES):
        return f" {PICTO_MARKER} " if raw.strip() else raw
    return raw


def _is_bold(span: dict) -> bool:
    return "Bold" in span.get("font", "") or bool(span.get("flags", 0) & 16)


def _block_from_dict(block: dict) -> TextBlock | None:
    lines_out: list[str] = []
    bold_chars = total_chars = 0
    lead_bold: list[str] = []
    in_lead = True
    for line in block.get("lines", []):
        parts = []
        for span in line.get("spans", []):
            t = _span_text(span)
            parts.append(t)
            n = len(span.get("text", "").strip())
            total_chars += n
            if _is_bold(span):
                bold_chars += n
            if in_lead and n:
                if _is_bold(span):
                    lead_bold.append(span.get("text", ""))
                elif PICTO_MARKER not in t:
                    in_lead = False
        lines_out.append("".join(parts))
    text = _join_lines(lines_out)
    text = clean_text(text)
    if not text or text == PICTO_MARKER:
        return None
    is_heading = total_chars > 0 and bold_chars / total_chars > 0.6 and len(text) < 160
    title = clean_text(_join_lines(lead_bold)) if lead_bold else None
    if title is not None and not (3 <= len(title) <= 140):
        title = None
    bbox = tuple(round(v, 2) for v in block["bbox"])
    return TextBlock(text=text, bbox=bbox, is_heading=is_heading, title=title)  # type: ignore[arg-type]


def _join_lines(lines: list[str]) -> str:
    """Join visual lines, repairing words hyphenated across a line break."""
    out = ""
    for line in lines:
        line = line.rstrip()
        if not line.strip():
            continue
        if not out:
            out = line.strip()
        elif out.endswith("-") and line[:1].islower():
            out = out[:-1] + line.lstrip()
        else:
            out = out + " " + line.strip()
    return out


def _detect_printed_page(blocks: list[TextBlock]) -> str | None:
    candidates = blocks[:2] + blocks[-3:]
    for b in candidates:
        for pat in _LABEL_PATTERNS:
            m = pat.match(b.text.strip())
            if m:
                return m.group(1)
    return None


def _is_page_furniture(block: TextBlock, page_height: float, printed: str | None) -> bool:
    """Headers/footers that only carry the page label."""
    if printed is None:
        return False
    t = block.text.strip()
    near_edge = block.bbox[1] < 45 or block.bbox[3] > page_height - 40
    return near_edge and printed in t and len(t) < 70


def extract_page(page: pymupdf.Page, *, ocr_enabled: bool = True, ocr_language: str = "fra",
                 ocr_min_text_chars: int = 40) -> PageContent:
    content = PageContent(page_number=page.number + 1, width=page.rect.width, height=page.rect.height)
    raw = page.get_text("dict")
    blocks: list[TextBlock] = []
    for block in raw.get("blocks", []):
        if block.get("type") == 1:  # image block
            x0, y0, x1, y1 = block["bbox"]
            if (x1 - x0) <= PICTO_IMAGE_MAX_SIDE and (y1 - y0) <= PICTO_IMAGE_MAX_SIDE:
                blocks.append(TextBlock(text=PICTO_MARKER, bbox=tuple(round(v, 2) for v in block["bbox"])))  # type: ignore[arg-type]
            continue
        tb = _block_from_dict(block)
        if tb:
            blocks.append(tb)

    # Attach stand-alone pictogram markers to the following text block, so that
    # "[pictogramme] Témoin de pression d'huile" stays one unit.
    merged: list[TextBlock] = []
    pending: TextBlock | None = None
    for b in blocks:
        if b.text == PICTO_MARKER:
            pending = b
            continue
        if pending is not None:
            b = TextBlock(text=f"{PICTO_MARKER} {b.text}", bbox=_union(pending.bbox, b.bbox),
                          is_heading=b.is_heading, title=b.title)
            pending = None
        merged.append(b)

    native_chars = sum(len(b.text) for b in merged)
    if native_chars < ocr_min_text_chars and ocr_enabled and _has_images(raw):
        ocr_blocks = ocr.ocr_page(page, language=ocr_language)
        if ocr_blocks is None:
            content.ocr_skipped = True
        else:
            ocr_text = [TextBlock(text=clean_text(t), bbox=bb) for t, bb in ocr_blocks if _plausible_ocr(clean_text(t))]
            if ocr_text:
                # native text (e.g. a figure title) is kept; OCR only adds what the text layer lacks
                merged = merged + ocr_text
                content.ocr = True

    content.printed_page = _detect_printed_page(merged)
    content.blocks = [b for b in merged if not _is_page_furniture(b, content.height, content.printed_page)]
    return content


_WORD_RE = re.compile(r"[A-Za-zÀ-ÿ]{4,}")


def _plausible_ocr(text: str) -> bool:
    """Reject OCR noise produced on drawings (e.g. 'Lg MM 5: | FRS')."""
    if len(text) < 12:
        return False
    words = _WORD_RE.findall(text)
    letters = sum(ch.isalpha() for ch in text)
    return len(words) >= 2 and letters / max(len(text), 1) > 0.6


def _has_images(raw: dict) -> bool:
    return any(b.get("type") == 1 for b in raw.get("blocks", []))


def _union(a: tuple[float, ...], b: tuple[float, ...]) -> tuple[float, float, float, float]:
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def extract_pdf(path: str | Path, **kwargs) -> list[PageContent]:
    """Extract every page of a PDF. Raises ``ValueError`` on unreadable files."""
    path = Path(path)
    try:
        doc = pymupdf.open(path)
    except Exception as exc:  # pymupdf raises various error types
        raise ValueError(f"cannot open PDF {path.name}: {exc}") from exc
    if not doc.is_pdf:
        raise ValueError(f"{path.name} is not a PDF")
    if doc.needs_pass:
        raise ValueError(f"{path.name} is password protected")
    try:
        return [extract_page(page, **kwargs) for page in doc]
    finally:
        doc.close()


def page_count(path: str | Path) -> int:
    with pymupdf.open(path) as doc:
        return doc.page_count
