"""Locate lit warning lights on a dashboard photo and normalise them to the manuals' style.

Motivation (measured, see docs/TEST_REPORT_V2.md): CLIP on the WHOLE photo is dominated by the
dashboard (gauges, dark background) and rarely matches the small monochrome pictograms of the
manuals. Lit lights are bright and saturated, so they can be isolated cheaply:

1. mask = pixels that are bright (max channel > 150) and saturated (chroma > 70), or near-white;
2. connected components (8-connectivity), keep blobs with a plausible size;
3. each blob → square crop with a margin → grayscale → autocontrast → light symbol on dark
   background, which is how pictograms are printed in the manuals.

The crops are only used as extra queries for photo → pictogram search; the original photo is
still analysed by the VLM and searched as a whole.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage


def lit_regions(img: Image.Image, max_regions: int = 3, min_area_ratio: float = 0.0004,
                max_area_ratio: float = 0.25) -> list[tuple[int, int, int, int]]:
    rgb = np.asarray(img.convert("RGB"), dtype=np.int16)
    mx = rgb.max(axis=2)
    mn = rgb.min(axis=2)
    mask = ((mx > 150) & (mx - mn > 70)) | (mn > 225)
    mask = ndimage.binary_closing(mask, structure=np.ones((3, 3)), iterations=2)
    labels, n = ndimage.label(mask, structure=np.ones((3, 3)))
    if n == 0:
        return []
    h, w = mask.shape
    total = h * w
    boxes = []
    for sl, idx in zip(ndimage.find_objects(labels), range(1, n + 1)):
        if sl is None:
            continue
        area = int((labels[sl] == idx).sum())
        if not (min_area_ratio * total <= area <= max_area_ratio * total):
            continue
        y0, y1, x0, x1 = sl[0].start, sl[0].stop, sl[1].start, sl[1].stop
        bw, bh = x1 - x0, y1 - y0
        if max(bw, bh) / max(1, min(bw, bh)) > 6:     # thin lines (gauge arcs, reflections)
            continue
        boxes.append((area, (x0, y0, x1, y1)))
    boxes.sort(key=lambda t: -t[0])
    return [b for _, b in boxes[:max_regions]]


def normalise_crop(img: Image.Image, box: tuple[int, int, int, int], margin: float = 0.35) -> Image.Image:
    x0, y0, x1, y1 = box
    side = int(max(x1 - x0, y1 - y0) * (1 + 2 * margin))
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    crop = img.crop((cx - side // 2, cy - side // 2, cx + side // 2, cy + side // 2))
    g = ImageOps.autocontrast(crop.convert("L"), cutoff=1)
    return Image.merge("RGB", (g, g, g))


def pictogram_queries(img: Image.Image, max_regions: int = 3) -> list[Image.Image]:
    return [normalise_crop(img, b) for b in lit_regions(img, max_regions=max_regions)]
