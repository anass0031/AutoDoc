import pymupdf
import pytest

from autodoc.ingestion import ocr
from autodoc.ingestion.pdf_extractor import PICTO_MARKER, clean_text, extract_pdf


def test_extracts_text_pages_and_bboxes(manuals_dir):
    pages = extract_pdf(manuals_dir / "vp.pdf")
    assert [p.page_number for p in pages] == [1, 2]
    text = pages[0].text
    assert "Témoin de pression d’huile" in text
    assert "coupez le contact" in text
    assert "Témoin de charge de la batterie" in pages[1].text
    for b in pages[0].blocks:
        x0, y0, x1, y1 = b.bbox
        assert 0 <= x0 < x1 <= pages[0].width and 0 <= y0 < y1 <= pages[0].height


def test_detects_section_titles_and_printed_page(manuals_dir):
    pages = extract_pdf(manuals_dir / "vp.pdf")
    titles = [b.title for b in pages[0].blocks if b.title]
    assert "Témoin de pression d’huile" in titles
    assert pages[0].printed_page == "101"
    assert pages[1].printed_page == "102"
    # the footer carrying only the page label is not kept as content
    assert all("Faites connaissance" not in b.text for b in pages[0].blocks)


def test_pictogram_codepoints_are_replaced():
    raw = " Témoin‑moteur \U0001F87A 284 km"
    assert clean_text(raw) == f"{PICTO_MARKER} Témoin-moteur → 284 km"
    assert clean_text(" ") == PICTO_MARKER


def test_rejects_non_pdf(tmp_path):
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"not a pdf at all")
    with pytest.raises(ValueError):
        extract_pdf(bad)


def test_scanned_page_goes_through_ocr_path(tmp_path):
    """A page with no text layer but an image is an OCR candidate.

    With Tesseract installed the page is OCR'd; without it, the page is
    reported as skipped instead of being silently treated as empty.
    """
    src = pymupdf.open()
    p = src.new_page(width=400, height=300)
    p.insert_text((30, 150), "Témoin de pression d'huile : arrêtez-vous", fontsize=18)
    pix = p.get_pixmap(dpi=200)
    scan = pymupdf.open()
    sp = scan.new_page(width=400, height=300)
    sp.insert_image(sp.rect, pixmap=pix)
    path = tmp_path / "scan.pdf"
    scan.save(path)

    page = extract_pdf(path, ocr_enabled=True)[0]
    if ocr.is_available():
        assert page.ocr and "huile" in page.text.lower()
    else:
        assert page.ocr_skipped and not page.ocr


@pytest.mark.skipif(not (pytest.importorskip("pathlib").Path("data/manuals/dacia_sandero3_nu1449-9.pdf").exists()),
                    reason="reference manual not downloaded")
def test_real_manual_oil_pressure_page():
    """On the real Sandero 3 manual, PDF page 112 holds the oil-pressure light."""
    pages = extract_pdf("data/manuals/dacia_sandero3_nu1449-9.pdf")
    assert len(pages) == 376
    p112 = pages[111]
    assert "Témoin de pression d’huile" in p112.text
    assert p112.printed_page == "110"
    assert PICTO_MARKER in p112.text
    assert "" not in "".join(p.text for p in pages)  # no raw private-use glyphs left
