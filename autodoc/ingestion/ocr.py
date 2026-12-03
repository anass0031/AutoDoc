"""Local OCR for scanned pages (EF-01), via PyMuPDF's Tesseract integration.

Tesseract is an external binary. When it is not installed, OCR is reported as
*skipped* (never silently treated as an empty page), so the ingestion report
shows exactly which pages could not be read.
"""

from __future__ import annotations

import logging
import os
import shutil
from functools import lru_cache
from pathlib import Path

import pymupdf

log = logging.getLogger(__name__)

_WINDOWS_DEFAULTS = (
    Path(r"C:\Program Files\Tesseract-OCR"),
    Path(r"C:\Program Files (x86)\Tesseract-OCR"),
)


@lru_cache(maxsize=1)
def tessdata_dir() -> str | None:
    """Return the tessdata directory if Tesseract is available, else None."""
    env = os.environ.get("TESSDATA_PREFIX")
    if env and Path(env).exists():
        return env
    exe = shutil.which("tesseract")
    roots = [Path(exe).parent] if exe else []
    roots += list(_WINDOWS_DEFAULTS)
    for root in roots:
        for cand in (root / "tessdata", root.parent / "share" / "tessdata"):
            if cand.exists():
                return str(cand)
    if exe:
        try:
            return pymupdf.get_tessdata()
        except Exception:
            return None
    return None


def is_available() -> bool:
    return tessdata_dir() is not None


def ocr_page(page: pymupdf.Page, language: str = "fra", dpi: int = 300) -> list[tuple[str, tuple]] | None:
    """OCR a page. Returns [(text, bbox)] or None if OCR is unavailable/failed."""
    tess = tessdata_dir()
    if tess is None:
        log.warning("OCR needed for page %s but Tesseract is not installed; page skipped", page.number + 1)
        return None
    try:
        tp = page.get_textpage_ocr(language=language, dpi=dpi, full=True, tessdata=tess)
        blocks = page.get_text("blocks", textpage=tp)
    except Exception as exc:
        log.warning("OCR failed on page %s: %s", page.number + 1, exc)
        return None
    return [(b[4], tuple(round(v, 2) for v in b[:4])) for b in blocks if b[6] == 0 and b[4].strip()]
