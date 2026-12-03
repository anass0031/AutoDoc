"""Render a cited page with the cited passage framed (EF-16)."""

from __future__ import annotations

from pathlib import Path

import pymupdf


def render_page_png(pdf_path: str | Path, page_number: int, highlight: tuple[float, float, float, float] | None = None,
                    zoom: float = 1.6) -> bytes:
    with pymupdf.open(pdf_path) as doc:
        if not 1 <= page_number <= doc.page_count:
            raise IndexError(f"page {page_number} out of range 1..{doc.page_count}")
        page = doc[page_number - 1]
        if highlight is not None:
            rect = pymupdf.Rect(*highlight) + (-3, -3, 3, 3)
            shape = page.new_shape()
            shape.draw_rect(rect)
            shape.finish(color=(0.86, 0.1, 0.1), width=2.0, fill=(1, 0.85, 0.2), fill_opacity=0.18)
            shape.commit(overlay=True)
        pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
        return pix.tobytes("png")
