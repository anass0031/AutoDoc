import pytest

from autodoc.vectorstore import AccessDenied


def test_index_contains_all_chunks(indexed):
    store = indexed.store
    for doc in indexed.registry.list():
        assert doc.status.value == "indexed"
        assert store.count(doc.document_id) == doc.chunk_count > 0


def test_retrieves_relevant_passage_with_page(indexed):
    vec = indexed.embedder.embed_query("témoin pression huile allumé sur route")
    res = indexed.store.search(vec, ["vp"], limit=3)
    top = res[0].chunk
    assert top.document_id == "test_sandero"
    assert "pression d’huile" in top.text
    assert top.page_number == 1
    assert res[0].score >= res[-1].score


def test_reindexing_is_idempotent(indexed):
    before = indexed.store.count()
    indexed.ingestion.ingest("test_sandero", force=True)
    indexed.ingestion.ingest("test_sandero", force=True)
    assert indexed.store.count() == before
    ids = [c.chunk_id for c in indexed.store.iter_document("test_sandero")]
    assert len(ids) == len(set(ids))


def test_unchanged_document_is_not_reembedded(indexed):
    rep = indexed.ingestion.ingest("test_sandero")  # no force
    assert rep.seconds == 0.0


def test_delete_document_removes_points(indexed):
    assert indexed.ingestion.delete("test_dokker")
    assert indexed.store.count("test_dokker") == 0
    assert indexed.registry.get("test_dokker") is None
    assert indexed.store.count("test_sandero") > 0


def test_vehicle_filter(indexed):
    vec = indexed.embedder.embed_query("témoin pression huile")
    both = indexed.store.search(vec, ["vp", "vu"], limit=10)
    assert {r.chunk.document_id for r in both} == {"test_sandero", "test_dokker"}
    only = indexed.store.search(vec, ["vp", "vu"], limit=10, vehicle_tags=["dokker"])
    assert {r.chunk.document_id for r in only} == {"test_dokker"}


def test_element_lookup(indexed):
    any_chunk = next(iter(indexed.store.iter_document("test_sandero")))
    assert indexed.store.get_chunk(any_chunk.element_id).chunk_id == any_chunk.chunk_id


def test_search_without_groups_is_refused(indexed):
    with pytest.raises(AccessDenied):
        indexed.store.search(indexed.embedder.embed_query("huile"), [], limit=3)


def test_reregistering_unchanged_file_keeps_index_state(indexed, manuals_dir, meta_vp):
    """Regression: register() used to reset index_version, forcing a full re-embedding."""
    before = indexed.registry.get("test_sandero")
    indexed.ingestion.register(manuals_dir / "vp.pdf", meta_vp)
    after = indexed.registry.get("test_sandero")
    assert after.index_version == before.index_version and after.status == before.status
    assert indexed.ingestion.ingest("test_sandero").seconds == 0.0
