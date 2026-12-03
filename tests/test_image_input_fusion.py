"""V2 — photo validation / preprocessing and Reciprocal Rank Fusion."""

import io

import pytest
from PIL import Image

from autodoc.rag.fusion import rrf
from autodoc.vision.image_input import InvalidImage, prepare_image
from tests.conftest import photo_of


def _png(size, color=(30, 30, 30)):
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, "PNG")
    return buf.getvalue()


def test_valid_photo_is_resized():
    p = prepare_image(photo_of("oil", size=(2000, 1500)), stored_max_side=1024, vlm_max_side=512)
    assert max(p.image.size) == 1024
    assert max(p.info.resized_to) == 512
    assert p.info.width == 2000 and p.info.height == 1500
    assert Image.open(io.BytesIO(p.vlm_jpeg)).format == "JPEG"


def test_rejections():
    with pytest.raises(InvalidImage):
        prepare_image(b"")
    with pytest.raises(InvalidImage):
        prepare_image(b"not an image at all")
    with pytest.raises(InvalidImage):
        prepare_image(b"x" * (2 * 1024 * 1024), max_mb=1)
    buf = io.BytesIO()
    Image.new("RGB", (10, 10)).save(buf, "GIF")
    with pytest.raises(InvalidImage):
        prepare_image(buf.getvalue())


def test_quality_flags_degraded_photos():
    good = prepare_image(photo_of("oil", size=(800, 600)))
    assert good.degraded_reasons == []          # a dark dashboard with a lit light is normal
    bad = prepare_image(photo_of("oil", size=(300, 220), blur=6, dark=0.3))
    assert {"floue", "sombre", "petite"} <= set(bad.degraded_reasons)


def test_rrf_basic():
    fused = dict(rrf([["a", "b", "c"], ["b", "a"], ["b"]], k=60))
    assert fused["b"] > fused["a"] > fused["c"]
    assert fused["b"] == pytest.approx(1 / 62 + 1 / 61 + 1 / 61)


def test_rrf_weights_and_duplicates():
    fused = rrf([["a", "a", "b"], ["b"]], k=1, weights=[1.0, 0.1])
    scores = dict(fused)
    assert scores["a"] == pytest.approx(1 / 2)          # counted once, at best rank
    assert scores["b"] == pytest.approx(1 / 3 + 0.1 / 2)
    assert fused[0][0] == "a"
