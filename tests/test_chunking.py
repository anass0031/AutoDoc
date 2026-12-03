from autodoc.ingestion.chunker import chunk_document, embedding_text
from autodoc.ingestion.pdf_extractor import PageContent, TextBlock, extract_pdf


def test_chunks_keep_metadata_and_page(manuals_dir, meta_vp):
    pages = extract_pdf(manuals_dir / "vp.pdf")
    chunks = chunk_document(pages, meta_vp)
    assert chunks
    for c in chunks:
        assert c.document_id == "test_sandero"
        assert c.document_name == meta_vp.document_name
        assert c.vehicle_brand == "Dacia" and c.vehicle_model == "Sandero 3" and c.vehicle_year == 2024
        assert c.equipment_type == "particulier"
        assert c.access_permissions == ["vp"]
        assert c.page_number in (1, 2)
        assert c.element_id.startswith(f"test_sandero:p{c.page_number}:c")
        # traceability: the chunk text is really on that page
        assert c.text.split()[0].strip("[]") in pages[c.page_number - 1].text
    oil = next(c for c in chunks if "pression d’huile" in c.text)
    assert oil.page_number == 1 and oil.printed_page == "101"
    assert "Témoin de pression d’huile" in (oil.section or "")


def test_chunk_ids_are_deterministic(manuals_dir, meta_vp):
    pages = extract_pdf(manuals_dir / "vp.pdf")
    a = [c.chunk_id for c in chunk_document(pages, meta_vp)]
    b = [c.chunk_id for c in chunk_document(pages, meta_vp)]
    assert a == b and len(set(a)) == len(a)


def _page(n, texts):
    return PageContent(page_number=n, blocks=[TextBlock(text=t, bbox=(10, 10 + 20 * i, 300, 25 + 20 * i))
                                              for i, t in enumerate(texts)], width=400, height=600)


def test_duplicate_passages_are_dropped(meta_vp):
    same = "Contrôlez régulièrement le niveau d'huile moteur, véhicule à l'arrêt sur un sol horizontal."
    chunks = chunk_document([_page(1, [same]), _page(2, [same])], meta_vp)
    assert len(chunks) == 1


def test_long_sections_are_split_under_max(meta_vp):
    sentence = "Le témoin d'alerte s'allume lorsque le niveau de liquide est insuffisant. "
    pages = [_page(1, [sentence * 60])]
    chunks = chunk_document(pages, meta_vp, target_chars=800, max_chars=1000)
    assert len(chunks) > 1
    assert all(len(c.text) <= 1000 for c in chunks)
    assert all(c.page_number == 1 for c in chunks)


def test_chunks_never_cross_pages(meta_vp):
    pages = [_page(1, ["Premier paragraphe utile sur la page un du manuel."]),
             _page(2, ["Second paragraphe utile sur la page deux du manuel."])]
    chunks = chunk_document(pages, meta_vp)
    assert {c.page_number for c in chunks} == {1, 2}
    assert all(("un" in c.text) != ("deux" in c.text) for c in chunks)


def test_embedding_text_has_vehicle_header(manuals_dir, meta_vp):
    c = chunk_document(extract_pdf(manuals_dir / "vp.pdf"), meta_vp)[0]
    assert embedding_text(c).startswith("Dacia Sandero 3")
