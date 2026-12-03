"""V1 acceptance criterion, on the REAL index (BGE-M3 + Qdrant) and REAL LLM (Ollama).

    « Que signifie le voyant de pression d'huile sur une Dacia ? »
    -> answer from an authorized manual, citing the actual document name and page.
    Information absent from the manuals -> explicit abstention.

Requires: `python -m autodoc.cli ingest` done, Ollama running with the
configured model, and the API stopped (embedded Qdrant is single-process).
Run with:  pytest -m integration
"""

import pytest

from autodoc.config import get_settings
from autodoc.schemas import AskRequest

pytestmark = pytest.mark.integration

# PDF pages (1-based) describing the oil-pressure warning light in each manual,
# checked manually in the PDFs.
OIL_PAGES = {
    "dacia_sandero3_nu1449": {112},
    "dacia_sandero_logan_jogger_nu1386": {129},
    "dacia_sandero2_nu993": {54},
    "dacia_duster_nu1271": {78},
    "dacia_dokker_nu984": {62},
}


@pytest.fixture(scope="module")
def pipeline():
    from autodoc.rag.llm import OllamaAnswerGenerator
    from autodoc.rag.pipeline import build_default_pipeline

    s = get_settings()
    if not OllamaAnswerGenerator(s).is_available():
        pytest.skip(f"Ollama model {s.llm_model} not available")
    try:
        p = build_default_pipeline(s)
    except RuntimeError as exc:  # embedded Qdrant locked by a running API
        pytest.skip(f"index not accessible: {exc}")
    if p.store.count() == 0:
        pytest.skip("index is empty: run `python -m autodoc.cli ingest`")
    yield p
    p.store.close()


@pytest.fixture(scope="module")
def chef():
    from autodoc.schemas import User

    return User(user_id="chef", display_name="Chef", role="chef_atelier", groups=["vp", "vu"])


def test_oil_pressure_question_is_answered_with_real_citation(pipeline, chef):
    resp = pipeline.answer(AskRequest(question="Que signifie le voyant de pression d'huile sur une Dacia?"), chef)
    print(resp.model_dump_json(indent=2))
    assert resp.status == "answered"
    assert resp.citations
    for c in resp.citations:
        chunk = pipeline.store.get_chunk(c.element_id)
        assert chunk is not None and chunk.document_id == c.document_id and chunk.page_number == c.page
        assert c.document_name.startswith("Notice d'utilisation Dacia")
    assert any(c.page in OIL_PAGES.get(c.document_id, set()) for c in resp.citations)
    assert "huile" in resp.answer.lower()


def test_vehicle_specific_question(pipeline, chef):
    resp = pipeline.answer(AskRequest(question="Que signifie le témoin de pression d'huile sur un Dokker ?"), chef)
    assert resp.status == "answered"
    assert {c.document_id for c in resp.citations} == {"dacia_dokker_nu984"}
    assert any(c.page == 62 for c in resp.citations)


def test_unavailable_information_is_not_invented(pipeline, chef):
    resp = pipeline.answer(AskRequest(question="Quel est le couple de serrage des vis de culasse du moteur ?"), chef)
    assert resp.status in ("no_source", "needs_clarification"), resp.answer
    if resp.status == "no_source":
        assert resp.citations == []


def test_mechanic_vu_only_gets_dokker(pipeline):
    from autodoc.schemas import User

    vu = User(user_id="meca_vu", display_name="VU", role="mecanicien", groups=["vu"])
    resp = pipeline.answer(AskRequest(question="Que signifie le voyant de pression d'huile ?"), vu)
    assert all(c.document_id == "dacia_dokker_nu984" for c in resp.citations)
