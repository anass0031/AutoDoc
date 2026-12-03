"""V2 acceptance on the REAL index (BGE-M3 + CLIP + Qdrant) and REAL VLM (Ollama).

promptV2: "A user uploads a photograph of a dashboard warning light and asks what it means.
AutoDoc must analyze the photograph, search the relevant Renault/Dacia documentation, retrieve
supporting information and provide a documented answer with page references. If the image is
ambiguous or evidence is insufficient, ask for clarification."

Requires: cli ingest + ingest-figures done, Ollama with qwen3-vl:4b-instruct, API stopped.
Run with:  pytest -m integration tests/test_v2_acceptance.py -s
"""

import io
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))

from autodoc.schemas import AskRequest, User  # noqa: E402

pytestmark = pytest.mark.integration

CHEF = User(user_id="chef", display_name="Chef", role="chef_atelier", groups=["vp", "vu"])


@pytest.fixture(scope="module")
def svc():
    from autodoc.api.services import Services

    try:
        s = Services.build()
    except RuntimeError as exc:
        pytest.skip(f"index not accessible: {exc}")
    if not s.analyzer.is_available():
        pytest.skip("VLM not available in Ollama")
    if s.figures.count() == 0:
        pytest.skip("figure index empty: run `python -m autodoc.cli ingest-figures`")
    yield s
    s.store.close()


def _photo(svc, document_id: str, page: int, caption_prefix: str, rgb, seed: int) -> tuple[bytes, list[str]]:
    from build_dataset import compose

    figs = svc.figures.list_page(document_id, page)
    fig = next(f for f in figs if f.element_type == "picto" and f.caption.startswith(caption_prefix))
    img = compose(svc.objects.get(fig.image_key), rgb, random.Random(seed), "clear")
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=90)
    return buf.getvalue(), [fig.element_id]


def test_oil_pressure_photo_is_answered_with_page_reference(svc):
    photo, _ = _photo(svc, "dacia_sandero3_nu1449", 112, "Témoin de pression d’huile", (235, 40, 30), 7)
    resp = svc.multimodal.answer(AskRequest(question="Que signifie ce voyant ? (Dacia Sandero 3)"), CHEF, photo)
    print(resp.model_dump_json(indent=2, exclude={"visual_analysis"}))
    assert resp.status in ("answered", "needs_clarification")
    assert resp.visual_observations, "the photo must be analysed"
    if resp.status == "answered":
        assert resp.citations
        for c in resp.citations:
            chunk = svc.store.get_chunk(c.element_id)
            assert chunk is not None and chunk.page_number == c.page and chunk.document_id == c.document_id
        assert any(c.document_id == "dacia_sandero3_nu1449" and c.page in (112, 113) for c in resp.citations)
    assert any(f.document_id == "dacia_sandero3_nu1449" for f in resp.retrieved_figures)


def test_non_dashboard_image_is_not_answered(svc):
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (800, 600), (120, 170, 230))
    ImageDraw.Draw(img).polygon([(0, 420), (300, 250), (520, 400), (800, 280), (800, 600), (0, 600)], fill=(70, 120, 60))
    buf = io.BytesIO()
    img.save(buf, "JPEG")
    resp = svc.multimodal.answer(AskRequest(question="Que signifie ce voyant ?"), CHEF, buf.getvalue())
    print(resp.status, resp.visual_observations, resp.uncertainties)
    assert resp.status in ("needs_clarification", "insufficient_evidence")
    assert resp.citations == []
