"""V2 — figure & pictogram extraction and indexing (EF-04)."""

import io
from pathlib import Path

import pymupdf
import pytest
from PIL import Image

from autodoc.figures.extractor import extract_figures, extract_page_figures
from autodoc.figures.store import CAPTION_VEC, IMAGE_VEC
from tests.conftest import TinyClip, picto_png


def test_image_pictograms_are_extracted_with_caption(manuals_dir):
    figs = extract_figures(manuals_dir / "vp.pdf")
    oil = [f for f in figs if f.caption.startswith("Témoin de pression d’huile")]
    bat = [f for f in figs if f.caption.startswith("Témoin de charge de la batterie")]
    assert len(oil) == 1 and len(bat) == 1
    assert oil[0].page_number == 1 and bat[0].page_number == 2
    assert oil[0].element_type == "picto" and oil[0].source == "image"
    img = Image.open(io.BytesIO(oil[0].png))
    assert img.width > 50 and oil[0].sha256


def test_vector_and_font_free_pictograms(tmp_path):
    """Pictograms drawn as small vector paths (Jogger-style) are found too."""
    doc = pymupdf.open()
    page = doc.new_page(width=300, height=200)
    shape = page.new_shape()
    shape.draw_rect(pymupdf.Rect(20, 50, 40, 64))
    shape.finish(color=(0, 0, 0), fill=(0, 0, 0))
    shape.draw_circle((30, 57), 4)
    shape.finish(color=(1, 1, 1), fill=(1, 1, 1))
    shape.commit()
    page.insert_text((46, 60), "Témoin de freinage", fontsize=10)
    figs = extract_page_figures(page)
    assert len(figs) == 1
    assert figs[0].source == "vector" and figs[0].element_type == "picto"
    assert figs[0].caption == "Témoin de freinage"


def test_large_images_are_figures(tmp_path):
    doc = pymupdf.open()
    page = doc.new_page(width=400, height=400)
    page.insert_image(pymupdf.Rect(50, 50, 250, 200), stream=picto_png("battery", size=(400, 300)))
    page.insert_text((60, 215), "Emplacement de la batterie", fontsize=10)
    figs = extract_page_figures(page)
    assert len(figs) == 1 and figs[0].element_type == "figure"
    assert figs[0].caption == "Emplacement de la batterie"


def test_blank_regions_are_ignored():
    doc = pymupdf.open()
    page = doc.new_page(width=300, height=200)
    page.insert_image(pymupdf.Rect(20, 20, 60, 60), stream=_uniform_png())
    assert extract_page_figures(page) == []


def _uniform_png():
    buf = io.BytesIO()
    Image.new("RGB", (40, 40), (200, 200, 200)).save(buf, "PNG")
    return buf.getvalue()


def test_figure_index_and_object_store(indexed):
    rec = indexed.registry.get("test_sandero")
    assert rec.figure_count == indexed.figures.count("test_sandero") >= 2
    assert rec.picto_count >= 2
    page1 = indexed.figures.list_page("test_sandero", 1)
    oil = next(f for f in page1 if f.caption.startswith("Témoin de pression d’huile"))
    assert oil.element_id.startswith("test_sandero:p1:i")
    assert oil.access_permissions == ["vp"] and oil.vehicle_model == "Sandero 3"
    png = indexed.objects.get(oil.image_key)
    assert png[:8] == b"\x89PNG\r\n\x1a\n"


def test_photo_to_pictogram_search(indexed):
    photo = Image.open(io.BytesIO(picto_png("oil")))
    hits = indexed.figures.search(TinyClip().embed_images([photo])[0], ["vp"], using=IMAGE_VEC, limit=3)
    assert hits[0].figure.caption.startswith("Témoin de pression d’huile")
    assert hits[0].via == "image_to_image"


def test_caption_search(indexed):
    vec = indexed.embedder.embed_query("témoin charge batterie")
    hits = indexed.figures.search(vec, ["vp"], using=CAPTION_VEC, limit=3)
    assert hits[0].figure.caption.startswith("Témoin de charge de la batterie")


def test_figure_search_respects_groups(indexed):
    photo = Image.open(io.BytesIO(picto_png("oil")))
    vec = TinyClip().embed_images([photo])[0]
    assert all(h.figure.document_id == "test_dokker" for h in indexed.figures.search(vec, ["vu"], using=IMAGE_VEC))
    assert all(h.figure.document_id == "test_sandero" for h in indexed.figures.search(vec, ["vp"], using=IMAGE_VEC))


def test_figure_reindex_is_idempotent(indexed):
    n = indexed.figures.count()
    indexed.figure_ingestion.ingest("test_sandero")
    indexed.figure_ingestion.ingest("test_sandero")
    assert indexed.figures.count() == n


@pytest.mark.skipif(not Path("data/manuals/dacia_dokker_nu984-18.pdf").exists(), reason="manuals not downloaded")
def test_real_manuals_three_pictogram_kinds():
    """Oil-pressure pictogram on real pages: image (Sandero 3), font glyph (Dokker), vector (Jogger)."""
    cases = [("data/manuals/dacia_sandero3_nu1449-9.pdf", 112, "image"),
             ("data/manuals/dacia_dokker_nu984-18.pdf", 62, "font"),
             ("data/manuals/dacia_sandero_logan_jogger_nu1386-8.pdf", 129, "vector")]
    for path, page, source in cases:
        with pymupdf.open(path) as doc:
            figs = extract_page_figures(doc[page - 1])
        oil = [f for f in figs if f.element_type == "picto" and f.caption.startswith("Témoin de pression d’huile")]
        assert oil and oil[0].source == source, (path, [(f.source, f.caption[:30]) for f in figs])
