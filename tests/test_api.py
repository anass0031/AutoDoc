"""End-to-end API flow: upload -> ingest -> list -> ask -> page image -> delete."""

import time

import pytest
from fastapi.testclient import TestClient

from autodoc.api.main import create_app
from tests.conftest import TOKENS

CHEF = {"Authorization": f"Bearer {TOKENS['chef']}"}
VP = {"Authorization": f"Bearer {TOKENS['meca_vp']}"}


@pytest.fixture
def client(services):
    return TestClient(create_app(services))


def _upload(client, manuals_dir, doc_id="up_sandero", groups="vp"):
    with open(manuals_dir / "vp.pdf", "rb") as f:
        return client.post(
            "/documents/upload", headers=CHEF, files={"file": ("vp.pdf", f, "application/pdf")},
            data={"document_id": doc_id, "document_name": "Notice importée", "vehicle_brand": "Dacia",
                  "vehicle_model": "Sandero 3", "vehicle_year": "2024", "equipment_type": "particulier",
                  "access_permissions": groups, "vehicle_tags": "sandero"},
        )


def _wait_indexed(client, doc_id, timeout=30):
    end = time.time() + timeout
    while time.time() < end:
        d = client.get(f"/documents/{doc_id}", headers=CHEF).json()
        if d["status"] in ("indexed", "failed"):
            return d
        time.sleep(0.1)
    raise AssertionError("ingestion did not finish")


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["qdrant_collection"] == "test_chunks" and body["users_configured"] == 3


def test_me(client):
    assert client.get("/me", headers=VP).json() == {
        "user_id": "meca_vp", "display_name": "Méca VP", "role": "mecanicien", "groups": ["vp"]}


def test_full_document_lifecycle(client, manuals_dir):
    r = _upload(client, manuals_dir)
    assert r.status_code == 201, r.text
    assert r.json()["page_count"] == 2 and r.json()["status"] == "uploaded"

    assert client.post("/documents/up_sandero/ingest", headers=CHEF).status_code == 202
    doc = _wait_indexed(client, "up_sandero")
    assert doc["status"] == "indexed" and doc["chunk_count"] > 0

    assert "sandero" in client.get("/vehicles", headers=VP).json()["tags"]

    ans = client.post("/ask", headers=VP, json={"question": "Que signifie le témoin de pression d'huile ?"})
    assert ans.status_code == 200
    body = ans.json()
    assert body["status"] == "answered"
    cit = body["citations"][0]
    assert cit["document_id"] == "up_sandero" and cit["page"] == 1

    img = client.get(f"/documents/up_sandero/pages/{cit['page']}/image",
                     params={"element_id": cit["element_id"]}, headers=VP)
    assert img.status_code == 200 and img.content[:8] == b"\x89PNG\r\n\x1a\n"
    bad = client.get("/documents/up_sandero/pages/2/image", params={"element_id": cit["element_id"]}, headers=VP)
    assert bad.status_code == 422

    assert client.delete("/documents/up_sandero", headers=CHEF).status_code == 204
    assert client.get("/documents/up_sandero", headers=CHEF).status_code == 404
    again = client.post("/ask", headers=VP, json={"question": "Que signifie le témoin de pression d'huile ?"}).json()
    assert again["status"] == "no_source"


def test_upload_validation(client, manuals_dir, tmp_path):
    fake = tmp_path / "fake.pdf"
    fake.write_bytes(b"hello")
    with open(fake, "rb") as f:
        r = client.post("/documents/upload", headers=CHEF, files={"file": ("fake.pdf", f, "application/pdf")},
                        data={"document_id": "fake_doc", "document_name": "F", "vehicle_brand": "Dacia",
                              "vehicle_model": "F", "equipment_type": "particulier", "access_permissions": "vp"})
    assert r.status_code == 415
    assert _upload(client, manuals_dir, doc_id="Bad ID!").status_code == 422
    assert _upload(client, manuals_dir, groups=" ").status_code == 422


def test_ask_validation(client):
    assert client.post("/ask", headers=VP, json={"question": ""}).status_code == 422
    assert client.post("/ask", headers=VP, json={"question": "x" * 5000}).status_code == 422


def test_page_out_of_range(client, manuals_dir):
    _upload(client, manuals_dir)
    assert client.get("/documents/up_sandero/pages/99/image", headers=CHEF).status_code == 404
