"""Compare the three retrieval configurations on the SAME held-out test set (promptV3 §5).

    python -m finetune.evaluate [--answers N] [--no-mlflow]

A  baseline     BGE-M3 order (no reranker)
B  original     cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 reranks the BGE-M3 top 20
C  finetuned    the adapted reranker (models/reranker/finetuned/CURRENT) reranks the same top 20

Ranking metrics (binary relevance = candidate on the source page): nDCG@5, MRR@10, Recall@5, Hit@5,
reranking latency per query. Answer-level metrics on a subset (full V1 RAG chain with each reranker):
answered rate, answer relevance (a citation on the source page), citation precision (share of
citations on the source page).

Outputs in eval/results/reranker_<run>/: per_query.csv, answers.csv, metrics.json, comparison.md,
ranking_metrics.png, report.md. Values are observed values only, including negative results.
"""

from __future__ import annotations

import argparse
import os
import csv
import json
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from finetune.candidates import build_candidates  # noqa: E402
from finetune.dataset import OUT as DATASET_DIR  # noqa: E402
from finetune.dataset import load_config, read_split  # noqa: E402
from finetune.metrics import hit_at_k, mrr_at_k, ndcg_at_k, recall_at_k  # noqa: E402

CONFIGS = ["none", "original", "finetuned"]
LABELS = {"none": "A. sans reranker", "original": "B. reranker initial", "finetuned": "C. reranker adapté"}


def rank(cands: list[dict], scores: list[float] | None) -> list[dict]:
    if scores is None:
        return list(cands)  # BGE-M3 order
    return [c for _, c in sorted(zip(scores, cands), key=lambda sc: -sc[0])]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", type=int, default=None, help="number of test questions answered end-to-end")
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args(argv)

    from autodoc.config import get_settings
    from autodoc.rerank import build_reranker, reranker_label

    cfg = load_config()
    s = get_settings()
    test = read_split("test")
    if not test:
        raise SystemExit("empty test set")
    cands = build_candidates(test, cfg["splits"]["test"], cfg["evaluation"]["candidates_top_k"])
    rerankers = {name: build_reranker(s, name) for name in CONFIGS}
    run = datetime.now().strftime("reranker_%Y%m%d_%H%M")
    out = ROOT / "eval" / "results" / run
    out.mkdir(parents=True, exist_ok=True)

    per_query = []
    for q in cands:
        for name, rr in rerankers.items():
            t0 = time.perf_counter()
            scores = None if name == "none" else rr.scores(q["question"], [c["text"] for c in q["candidates"]])
            latency = (time.perf_counter() - t0) * 1000
            rels = [c["relevant"] for c in rank(q["candidates"], scores)]
            per_query.append({"id": q["id"], "config": name, "document_id": q["document_id"],
                              "candidates": len(rels), "relevant_in_candidates": sum(rels),
                              "ndcg@5": ndcg_at_k(rels, 5), "mrr@10": mrr_at_k(rels, 10),
                              "recall@5": recall_at_k(rels, 5), "hit@5": hit_at_k(rels, 5),
                              "rerank_latency_ms": round(latency, 1)})
        if len(per_query) % 60 == 0:
            print(f"ranked {len(per_query) // 3}/{len(cands)}", flush=True)

    metrics: dict = {"run": run, "test_questions": len(cands), "test_documents": cfg["splits"]["test"],
                     "dataset": json.loads((DATASET_DIR / "manifest.json").read_text(encoding="utf-8"))["counts"],
                     "rerankers": {n: reranker_label(r) or "none" for n, r in rerankers.items()}, "ranking": {}}
    for name in CONFIGS:
        rows = [r for r in per_query if r["config"] == name]
        lat = [r["rerank_latency_ms"] for r in rows]
        metrics["ranking"][name] = {
            "ndcg@5": round(float(np.mean([r["ndcg@5"] for r in rows])), 4),
            "mrr@10": round(float(np.mean([r["mrr@10"] for r in rows])), 4),
            "recall@5": round(float(np.mean([r["recall@5"] for r in rows])), 4),
            "hit@5": round(float(np.mean([r["hit@5"] for r in rows])), 4),
            "rerank_latency_ms_median": round(statistics.median(lat), 1),
            "rerank_latency_ms_p95": round(float(np.percentile(lat, 95)), 1),
        }
    # share of questions whose source page is even among the 20 candidates (upper bound for every config)
    metrics["source_page_in_top20_%"] = round(100 * float(np.mean([any(c["relevant"] for c in q["candidates"]) for q in cands])), 1)

    # ------------------------------------------------------------- answers
    answers = []
    n_ans = args.answers if args.answers is not None else cfg["evaluation"]["answer_subset"]
    if n_ans:
        from autodoc.rag.pipeline import build_default_pipeline
        from autodoc.schemas import AskRequest, User

        user = User(user_id="eval", display_name="eval", role="chef_atelier", groups=["vp", "vu"])
        subset = test[:n_ans]
        for name, rr in rerankers.items():
            pipe = build_default_pipeline(s, reranker=rr)
            for e in subset:
                t0 = time.perf_counter()
                try:
                    r = pipe.answer(AskRequest(question=e["question"]), user)
                    pages = [(c.document_id, c.page) for c in r.citations]
                    good = [(e["document_id"], e["page_number"]) == p for p in pages]
                    answers.append({"id": e["id"], "config": name, "status": r.status,
                                    "relevant_answer": any(good), "citation_precision": (sum(good) / len(good)) if good else None,
                                    "n_citations": len(pages), "latency_s": round(time.perf_counter() - t0, 1)})
                except Exception as exc:
                    answers.append({"id": e["id"], "config": name, "status": f"error: {type(exc).__name__}",
                                    "relevant_answer": False, "citation_precision": None, "n_citations": 0,
                                    "latency_s": round(time.perf_counter() - t0, 1)})
                print(f"[answer] {name} {e['id']}: {answers[-1]['status']} relevant={answers[-1]['relevant_answer']}", flush=True)
            pipe.store.close()
        metrics["answers"] = {}
        for name in CONFIGS:
            rows = [a for a in answers if a["config"] == name]
            prec = [a["citation_precision"] for a in rows if a["citation_precision"] is not None]
            metrics["answers"][name] = {
                "n": len(rows), "answered_%": round(100 * float(np.mean([a["status"] == "answered" for a in rows])), 1),
                "answer_relevance_%": round(100 * float(np.mean([a["relevant_answer"] for a in rows])), 1),
                "citation_precision_%": round(100 * float(np.mean(prec)), 1) if prec else None,
                "latency_median_s": round(statistics.median([a["latency_s"] for a in rows]), 1),
            }

    # ------------------------------------------------------------- outputs
    _csv(out / "per_query.csv", per_query)
    if answers:
        _csv(out / "answers.csv", answers)
    (out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    table = _table(metrics)
    (out / "comparison.md").write_text(table, encoding="utf-8")
    _plot(metrics, out / "ranking_metrics.png")
    (out / "report.md").write_text(_report(metrics, table), encoding="utf-8")
    if not args.no_mlflow:
        import mlflow

        mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"))
        mlflow.set_experiment("autodoc-reranker-evaluation")
        with mlflow.start_run(run_name=run):
            for name, m in metrics["ranking"].items():
                mlflow.log_metrics({f"{name}_{k.replace('@', '_at_')}": v for k, v in m.items()})
            for f in ("metrics.json", "comparison.md", "ranking_metrics.png", "per_query.csv"):
                mlflow.log_artifact(str(out / f))
    print(table)
    print(f"results -> {out}")
    return 0


def _csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _table(m: dict) -> str:
    lines = ["| Configuration | nDCG@5 | MRR@10 | Recall@5 | Hit@5 | latence rerank médiane / p95 (ms) |",
             "|---|---:|---:|---:|---:|---|"]
    for name in CONFIGS:
        r = m["ranking"][name]
        lines.append(f"| {LABELS[name]} (`{m['rerankers'][name]}`) | {r['ndcg@5']:.4f} | {r['mrr@10']:.4f} | "
                     f"{r['recall@5']:.4f} | {r['hit@5']:.4f} | {r['rerank_latency_ms_median']} / {r['rerank_latency_ms_p95']} |")
    if m.get("answers"):
        lines += ["", "| Configuration | réponses (n) | répondu % | pertinence (page source citée) % | précision des citations % | latence médiane (s) |",
                  "|---|---:|---:|---:|---:|---:|"]
        for name in CONFIGS:
            a = m["answers"][name]
            lines.append(f"| {LABELS[name]} | {a['n']} | {a['answered_%']} | {a['answer_relevance_%']} | "
                         f"{a['citation_precision_%']} | {a['latency_median_s']} |")
    return "\n".join(lines) + "\n"


def _plot(m: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    keys = ["ndcg@5", "mrr@10", "recall@5"]
    x = np.arange(len(keys))
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, name in enumerate(CONFIGS):
        vals = [m["ranking"][name][k] for k in keys]
        bars = ax.bar(x + (i - 1) * 0.27, vals, 0.27, label=LABELS[name])
        ax.bar_label(bars, fmt="%.3f", fontsize=7)
    ax.set_xticks(x, keys)
    ax.set_ylim(0, 1.05)
    ax.set_title(f"Reranking — test set ({m['test_questions']} questions, manuals never seen in training)")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _report(m: dict, table: str) -> str:
    a, b, c = (m["ranking"][n]["ndcg@5"] for n in CONFIGS)
    verdict = ("the adapted reranker improves nDCG@5 over the original one" if c > b
               else "the adaptation does NOT improve nDCG@5 over the original reranker")
    return (f"# V2.1 — reranker comparison (`{m['run']}`)\n\n"
            f"Test set: {m['test_questions']} questions on manuals never used in training "
            f"({', '.join(m['test_documents'])}). Dataset counts: {m['dataset']}.\n"
            f"The source page is among the 20 BGE-M3 candidates for {m['source_page_in_top20_%']} % of the questions "
            f"(upper bound for every configuration: a reranker can only reorder these candidates).\n\n"
            f"{table}\n"
            f"Observed: nDCG@5 A={a:.4f}, B={b:.4f}, C={c:.4f} — {verdict}.\n\n"
            "These are observed values on this run, not guarantees. The test questions were generated by an LLM "
            "and verified automatically (see the dataset manifest for the manual-verification status).\n")


if __name__ == "__main__":
    sys.exit(main())
