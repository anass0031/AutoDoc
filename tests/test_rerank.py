"""V2.1 — reranker integration, metrics and dataset rules."""

import math

import pytest
import yaml

from autodoc.config import PROJECT_ROOT
from autodoc.rerank import NoReranker, build_reranker, reranker_label
from autodoc.schemas import AskRequest
from finetune.dataset import copy_ratio, form_check
from finetune.metrics import hit_at_k, mrr_at_k, ndcg_at_k, recall_at_k


class ReverseReranker:
    """Test double: puts the LAST candidate first (makes the reranking effect observable)."""

    name = "test"
    version = "reverse-1"

    def __init__(self):
        self.calls = []

    def rerank(self, query, candidates):
        self.calls.append((query, len(candidates)))
        return list(reversed(candidates))


def test_metrics():
    assert ndcg_at_k([1, 0, 0, 0, 0]) == 1.0
    assert ndcg_at_k([0, 1, 0, 0, 0]) == pytest.approx(1 / math.log2(3))
    assert ndcg_at_k([0, 0, 0, 0, 0, 1]) == 0.0
    assert mrr_at_k([0, 0, 1]) == pytest.approx(1 / 3)
    assert mrr_at_k([0] * 10 + [1]) == 0.0
    assert recall_at_k([1, 0, 1, 0, 0, 1], 5) == pytest.approx(2 / 3)
    assert hit_at_k([0, 0, 0, 0, 1]) == 1.0 and hit_at_k([0, 0, 0, 0, 0, 1]) == 0.0


def test_no_reranker_keeps_order():
    assert NoReranker().rerank("q", [1, 2, 3]) == [1, 2, 3]
    assert reranker_label(NoReranker()) is None


def test_unknown_or_missing_finetuned_reranker(settings, tmp_path):
    with pytest.raises(ValueError):
        build_reranker(settings, "magic")
    settings.reranker_finetuned_path = str(tmp_path / "nothing")
    with pytest.raises(RuntimeError, match="no fine-tuned reranker"):
        build_reranker(settings, "finetuned")


def test_text_pipeline_uses_reranker(indexed, users):
    rr = ReverseReranker()
    indexed.rag.reranker = rr
    indexed.settings.rerank_top_k = 3
    resp = indexed.rag.answer(AskRequest(question="Que signifie le témoin de pression d'huile ?"), users["chef"])
    assert rr.calls and rr.calls[-1][1] <= 3
    assert resp.versions.reranker == "test:reverse-1"


def test_multimodal_pipeline_uses_same_reranker(indexed, users):
    from tests.conftest import photo_of

    rr = ReverseReranker()
    indexed.rag.reranker = rr
    resp = indexed.multimodal.answer(AskRequest(question="Que signifie ce voyant ?"), users["meca_vp"], photo_of("oil"))
    assert rr.calls, "the fused candidates must go through the reranker"
    assert "test:reverse-1" == resp.versions.reranker


def test_dataset_form_rules():
    passage = "Il s’allume à la mise sous contact puis s’éteint après quelques secondes. Arrêtez-vous impérativement."
    assert form_check("Que dois-je faire si le voyant d'huile reste allumé en roulant ?", passage) is None
    assert form_check("Que dit la notice sur le voyant d'huile en roulant ?", passage) == "mentions_source"
    assert form_check("voyant huile allumé que faire", passage) == "no_question_mark"
    assert form_check("Huile ?", passage) == "length"
    copied = "Il s’allume à la mise sous contact puis s’éteint après quelques secondes ?"
    assert copy_ratio(copied, passage) > 0.5 and form_check(copied, passage) == "copies_passage"


def test_splits_have_no_document_leakage():
    cfg = yaml.safe_load((PROJECT_ROOT / "config" / "reranker.yaml").read_text(encoding="utf-8"))
    seen = {}
    for split, docs in cfg["splits"].items():
        for d in docs:
            assert d not in seen, f"{d} in {seen[d]} and {split}"
            seen[d] = split
    assert set(cfg["splits"]) == {"train", "validation", "test"}


@pytest.mark.slow
def test_original_cross_encoder_ranks_relevant_first():
    rr = build_reranker(name="original")
    scores = rr.scores("Que faire si le témoin de pression d'huile s'allume en roulant ?", [
        "Témoin de pression d’huile : s’il s’allume sur route, arrêtez-vous impérativement et coupez le contact.",
        "Réglage de la hauteur du siège conducteur à l’aide du levier.",
    ])
    assert scores[0] > scores[1]
