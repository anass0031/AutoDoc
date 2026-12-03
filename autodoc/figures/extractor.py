"""Extract figures and pictograms from PDF manuals (EF-04).

Three kinds of visual elements exist in the Dacia / Renault manuals:

* ``image``  — embedded raster images: figures, and in recent manuals the
  warning-light pictograms themselves (small images next to their label);
* ``font``   — pictograms drawn with symbol fonts (``NuN-*`` / ``NuP-*``:
  Dokker, Duster, Sandero 2), invisible to a plain image extraction;
* ``vector`` — pictograms drawn as small vector paths (Sandero/Jogger NU 1386).

Every element is rendered from the page (so what is stored is exactly what a
reader sees), keeps its page and bounding box, and receives a caption taken
from the neighbouring text (EF-04: "avec leur légende").
"""

from __future__ import annotations

import hashlib
import io
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image

from autodoc.ingestion.pdf_extractor import PICTO_FONT_PREFIXES, clean_text

log = logging.getLogger(__name__)


@dataclass
class ExtractedFigure:
    page_number: int
    index: int                      # position on the page (element id suffix)
    element_type: str               # picto | figure
    source: str                     # image | font | vector
    bbox: tuple[float, float, float, float]
    caption: str
    png: bytes = field(repr=False)
    width: int = 0
    height: int = 0
    sha256: str = ""


@dataclass
class _Line:
    text: str
    bbox: tuple[float, float, float, float]
    is_picto: bool


def _lines(page: pymupdf.Page) -> list[_Line]:
    out: list[_Line] = []
    for block in page.get_text("dict").get("blocks", []):
        for line in block.get("lines", []):
            spans = line.get("spans", [])
            text = "".join(s.get("text", "") for s in spans if not s.get("font", "").startswith(PICTO_FONT_PREFIXES))
            text = clean_text(text)
            is_picto = all(s.get("font", "").startswith(PICTO_FONT_PREFIXES) for s in spans if s.get("text", "").strip())
            out.append(_Line(text=text, bbox=tuple(line["bbox"]), is_picto=is_picto))
    return out


def _caption_for(bbox: tuple, lines: list[_Line], *, is_picto: bool, max_chars: int = 220) -> str:
    """Nearest meaningful text: same row to the right (pictograms), else just below,
    else just above (figures)."""
    x0, y0, x1, y1 = bbox
    cy = (y0 + y1) / 2
    best: tuple[float, int] | None = None
    for i, ln in enumerate(lines):
        if ln.is_picto or len(ln.text) < 3:
            continue
        lx0, ly0, lx1, ly1 = ln.bbox
        # right, same row
        if is_picto and ly0 - 4 <= cy <= ly1 + 4 and lx0 >= x1 - 3 and lx0 - x1 < 90:
            score = lx0 - x1
        # below, overlapping columns
        elif ly0 >= y1 - 2 and ly0 - y1 < (30 if is_picto else 45) and lx0 < x1 and lx1 > x0:
            score = 100 + (ly0 - y1)
        # above (figure titles)
        elif not is_picto and ly1 <= y0 + 2 and y0 - ly1 < 25 and lx0 < x1 and lx1 > x0:
            score = 200 + (y0 - ly1)
        else:
            continue
        if best is None or score < best[0]:
            best = (score, i)
    if best is None:
        return ""
    # the caption continues on the following lines of the same column
    i = best[1]
    text = lines[i].text
    j = i + 1
    while j < len(lines) and len(text) < max_chars:
        nxt = lines[j]
        if nxt.is_picto or not nxt.text or abs(nxt.bbox[0] - lines[i].bbox[0]) > 30 or nxt.bbox[1] - lines[j - 1].bbox[3] > 6:
            break
        text = (text[:-1] + nxt.text) if text.endswith("-") else f"{text} {nxt.text}"
        j += 1
    return text[:max_chars].strip()


def _render(page: pymupdf.Page, bbox: tuple, *, dpi: int, max_pixels: int, pad: float) -> Image.Image:
    rect = pymupdf.Rect(bbox) + (-pad, -pad, pad, pad)
    rect &= page.rect
    pix = page.get_pixmap(clip=rect, dpi=dpi, alpha=False)
    img = Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")
    img.thumbnail((max_pixels, max_pixels))
    return img


def _informative(img: Image.Image) -> bool:
    arr = np.asarray(img.convert("L"), dtype=np.float32)
    h, w = arr.shape
    inner = arr[h // 8: h - h // 8, w // 8: w - w // 8]  # ignore the rendering padding
    return inner.size > 0 and float(inner.std()) > 6.0  # not a blank / uniform patch


def _png(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, "PNG", optimize=True)
    return buf.getvalue()


def _overlaps(a: tuple, b: tuple, tol: float = 1.0) -> bool:
    return not (a[2] < b[0] - tol or b[2] < a[0] - tol or a[3] < b[1] - tol or b[3] < a[1] - tol)


def extract_page_figures(page: pymupdf.Page, *, min_side: float = 8.0, picto_max_side: float = 45.0,
                         max_pixels: int = 1024) -> list[ExtractedFigure]:
    lines = _lines(page)
    candidates: list[tuple[str, tuple]] = []
    page_area = page.rect.width * page.rect.height

    raw = page.get_text("dict")
    for block in raw.get("blocks", []):
        if block.get("type") == 1:
            x0, y0, x1, y1 = block["bbox"]
            w, h = x1 - x0, y1 - y0
            if min(w, h) < min_side or w * h > 0.9 * page_area:
                continue
            candidates.append(("image", (x0, y0, x1, y1)))
        else:
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    if span.get("font", "").startswith(PICTO_FONT_PREFIXES) and span.get("text", "").strip():
                        candidates.append(("font", tuple(span["bbox"])))

    # small vector drawings (pictograms drawn as paths)
    try:
        clusters = page.cluster_drawings()
    except Exception:
        clusters = []
    for r in clusters:
        w, h = r.width, r.height
        if min_side <= w <= picto_max_side and min_side <= h <= picto_max_side and max(w, h) / max(min(w, h), 1) < 4:
            box = (r.x0, r.y0, r.x1, r.y1)
            if not any(_overlaps(box, c[1]) for c in candidates):
                candidates.append(("vector", box))

    out: list[ExtractedFigure] = []
    seen: set[str] = set()
    for source, bbox in sorted(candidates, key=lambda c: (round(c[1][1]), c[1][0])):
        w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
        is_picto = max(w, h) <= picto_max_side
        img = _render(page, bbox, dpi=400 if is_picto else 150, max_pixels=256 if is_picto else max_pixels,
                      pad=1.5 if is_picto else 0)
        if not _informative(img):
            continue
        data = _png(img)
        digest = hashlib.sha256(data).hexdigest()
        if digest in seen:  # same rendering twice on one page
            continue
        seen.add(digest)
        out.append(ExtractedFigure(
            page_number=page.number + 1, index=len(out) + 1,
            element_type="picto" if is_picto else "figure", source=source,
            bbox=tuple(round(v, 2) for v in bbox),  # type: ignore[arg-type]
            caption=_caption_for(bbox, lines, is_picto=is_picto),
            png=data, width=img.width, height=img.height, sha256=digest,
        ))
    return out


def extract_figures(path: str | Path, **kwargs) -> list[ExtractedFigure]:
    with pymupdf.open(path) as doc:
        figures: list[ExtractedFigure] = []
        for page in doc:
            try:
                figures += extract_page_figures(page, **kwargs)
            except Exception as exc:  # a broken page must not stop the manual
                log.warning("figure extraction failed on %s p.%d: %s", Path(path).name, page.number + 1, exc)
        return figures
