"""Real BGE-M3 model (downloaded from Hugging Face on first use)."""

import math

import pytest

from autodoc.config import Settings
from autodoc.embeddings import BGEM3Embedder

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def bge():
    try:
        e = BGEM3Embedder(Settings(_env_file=None, embedding_device="cpu"))
        e.embed_query("warmup")
    except Exception as exc:  # model not downloadable in this environment
        pytest.skip(f"BGE-M3 unavailable: {exc}")
    return e


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def test_dimension_and_normalisation(bge):
    v = bge.embed_query("Que signifie le voyant de pression d'huile ?")
    assert len(v) == 1024
    assert math.isclose(math.sqrt(_dot(v, v)), 1.0, rel_tol=1e-3)


def test_semantic_ranking(bge):
    q = bge.embed_query("Que signifie le voyant de pression d'huile sur une Dacia ?")
    oil, tyre, seat = bge.embed_documents([
        "Témoin de pression d’huile. S’il s’allume sur route, arrêtez-vous impérativement et coupez le contact.",
        "Contrôlez la pression des pneumatiques à froid une fois par mois.",
        "Réglage de la hauteur du siège conducteur à l'aide du levier.",
    ])
    assert _dot(q, oil) > _dot(q, tyre) > 0
    assert _dot(q, oil) > _dot(q, seat)


def test_batch_matches_single(bge):
    texts = ["Témoin de charge de la batterie", "Niveau du liquide de frein"]
    batch = bge.embed_documents(texts)
    single = bge.embed_query(texts[0])
    assert _dot(batch[0], single) > 0.999
