"""Validation and preprocessing of user photos.

Rules (Cahier des charges §5.1): JPEG / PNG / WebP, 8 MB max, reduced to
1 024 px for storage and CLIP, and to ``vlm_image_max_side`` (512 px, from the
benchmark) for the vision-language model. Simple quality measures are computed
so a degraded photo is reported as an uncertainty instead of being trusted.
"""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from autodoc.schemas import ImageInfo

ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}
# Quality thresholds. The Cahier (§10) uses global variance of the Laplacian / mean brightness,
# which flags every night-time dashboard (dark, mostly flat) as degraded. Measures used here:
#   sharpness = mean |Laplacian| of the 0.5 % strongest edges (blur 2 px -> ~7, sharp -> >15)
#   brightness = 99th percentile of the max RGB channel (are lit elements bright?)
#   contrast = p99 - p1 of luminance
SHARPNESS_MIN = 10.0
BRIGHTNESS_MIN = 100.0
CONTRAST_MIN = 60.0
SIDE_MIN = 400


class InvalidImage(ValueError):
    pass


@dataclass
class PreparedImage:
    image: Image.Image          # RGB, <= stored_max_side
    vlm_jpeg: bytes             # JPEG sent to the VLM (<= vlm_max_side)
    info: ImageInfo
    quality: dict
    degraded_reasons: list[str]


def _quality(img: Image.Image) -> dict:
    small = img.copy()
    small.thumbnail((1024, 1024))
    g = np.asarray(small.convert("L"), dtype=np.float32)
    lap = np.abs(-4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]) if min(g.shape) > 2 else g
    flat = np.sort(lap.ravel())
    top = flat[-max(1, flat.size // 200):]
    p1, p99 = np.percentile(g, [1, 99])
    # brightness of lit elements: max RGB channel (a saturated red light has low luminance)
    v = np.asarray(small, dtype=np.float32).max(axis=2)
    return {
        "sharpness": round(float(top.mean()), 1),
        "brightness": round(float(np.percentile(v, 99)), 1),
        "contrast": round(float(p99 - p1), 1),
        "min_side": int(min(img.size)),
    }


def degraded_reasons(q: dict) -> list[str]:
    reasons = []
    if q["sharpness"] < SHARPNESS_MIN:
        reasons.append("floue")
    if q["brightness"] < BRIGHTNESS_MIN:
        reasons.append("sombre")
    if q["contrast"] < CONTRAST_MIN:
        reasons.append("faible contraste")
    if q["min_side"] < SIDE_MIN:
        reasons.append("petite")
    return reasons


def prepare_image(data: bytes, *, max_mb: int = 8, stored_max_side: int = 1024, vlm_max_side: int = 512) -> PreparedImage:
    if not data:
        raise InvalidImage("empty file")
    if len(data) > max_mb * 1024 * 1024:
        raise InvalidImage(f"image larger than {max_mb} MB")
    try:
        img = Image.open(io.BytesIO(data))
        fmt = img.format
        img.verify()  # structural check
        img = Image.open(io.BytesIO(data))
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise InvalidImage("unreadable image") from exc
    if fmt not in ALLOWED_FORMATS:
        raise InvalidImage(f"unsupported format {fmt}; use JPEG, PNG or WebP")
    if img.width * img.height > 60_000_000:
        raise InvalidImage("image dimensions too large")
    img = ImageOps.exif_transpose(img).convert("RGB")
    orig_w, orig_h = img.size
    quality = _quality(img)
    img.thumbnail((stored_max_side, stored_max_side))
    vlm = img.copy()
    vlm.thumbnail((vlm_max_side, vlm_max_side))
    buf = io.BytesIO()
    vlm.save(buf, "JPEG", quality=90)
    info = ImageInfo(width=orig_w, height=orig_h, resized_to=vlm.size, bytes=len(data),
                     sha256=hashlib.sha256(data).hexdigest())
    return PreparedImage(image=img, vlm_jpeg=buf.getvalue(), info=info, quality=quality,
                         degraded_reasons=degraded_reasons(quality))
