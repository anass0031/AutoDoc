"""Access control (EF-06): a mechanic never sees a manual outside their groups,
neither through search, nor answers, nor page images, nor the document list."""

import pytest
from fastapi.testclient import TestClient

from autodoc.api.main import create_app
from autodoc.schemas import AskRequest
from tests.conftest import TOKENS


def _auth(user):
    return {"Authorization": f"Bearer {TOKENS[user]}"}


@pytest.fixture
def client(indexed):
    return TestClient(create_app(indexed))


def test_vector_search_is_filtered_before_retrieval(indexed):
    vec = indexed.embedder.embed_query("charge utile compartiment de chargement fourgon")
    vp = indexed.store.search(vec, ["vp"], limit=50)
    vu = indexed.store.search(vec, ["vu"], limit=50)
    assert vp and all(r.chunk.access_permissions == ["vp"] for r in vp)
    assert vu and all(r.chunk.access_permissions == ["vu"] for r in vu)
    assert all("compartiment de chargement" not in r.chunk.text for r in vp)


def test_rag_never_cites_unauthorized_manual(indexed, users):
    resp = indexed.rag.answer(AskRequest(question="Quelle est la charge utile du compartiment de chargement ?"),
                              users["meca_vp"])
    assert all(c.document_id == "test_sandero" for c in resp.citations)
    passages_given = indexed.generator.calls[-1]["sources"] if indexed.generator.calls else ""
    assert "Dokker" not in passages_given


def test_chef_sees_everything(indexed, users):
    vec = indexed.embedder.embed_query("témoin pression huile")
    docs = {r.chunk.document_id for r in indexed.store.search(vec, users["chef"].groups, limit=20)}
    assert docs == {"test_sandero", "test_dokker"}


def test_document_list_is_filtered(client):
    ids = lambda u: {d["document_id"] for d in client.get("/documents", headers=_auth(u)).json()}  # noqa: E731
    assert ids("meca_vp") == {"test_sandero"}
    assert ids("meca_vu") == {"test_dokker"}
    assert ids("chef") == {"test_sandero", "test_dokker"}


def test_unauthorized_document_and_page_image_are_404(client):
    assert client.get("/documents/test_dokker", headers=_auth("meca_vp")).status_code == 404
    assert client.get("/documents/test_dokker/pages/1/image", headers=_auth("meca_vp")).status_code == 404
    r = client.get("/documents/test_dokker/pages/1/image", headers=_auth("meca_vu"))
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"


def test_missing_or_bad_token_is_401(client):
    assert client.post("/ask", json={"question": "huile ?"}).status_code == 401
    assert client.get("/documents", headers={"Authorization": "Bearer nope"}).status_code == 401


def test_mechanic_cannot_manage_documents(client, manuals_dir):
    with open(manuals_dir / "vp.pdf", "rb") as f:
        r = client.post("/documents/upload", headers=_auth("meca_vp"),
                        files={"file": ("x.pdf", f, "application/pdf")},
                        data={"document_id": "x_doc", "document_name": "X", "vehicle_brand": "Dacia",
                              "vehicle_model": "X", "equipment_type": "particulier", "access_permissions": "vp"})
    assert r.status_code == 403
    assert client.delete("/documents/test_sandero", headers=_auth("meca_vp")).status_code == 403
    assert client.post("/documents/test_sandero/ingest", headers=_auth("meca_vp")).status_code == 403
