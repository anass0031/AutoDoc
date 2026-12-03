"""Run the V2 multimodal evaluation and compare with text-only answers.

    python eval/run_eval.py                 # retrieval metrics + full answers (VLM + LLM)
    python eval/run_eval.py --retrieval-only
    python eval/run_eval.py --limit 10

Phase 1 — retrieval (no generative model):
    picto Recall@5    : CLIP photo -> pictogram; is the source pictogram (or another
                        pictogram of the same light) in the top 5?
    page hit@5        : does the top-5 context contain an expected manual page?
                        multimodal (photo, no VLM description) vs text-only (same question)
Phase 2 — full answers (real VLM + LLM):
    status agreement, cited-page correctness, VLM colour accuracy, latency, model calls,
    multimodal answer vs text-only answer to the same question.

Results: eval/results/<run>/{results.csv, retrieval.csv, metrics.json, report.md}
Only observed values are written; nothing is extrapolated.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DATASET = ROOT / "eval" / "dataset"
CHEF = {"user_id": "eval_chef", "display_name": "Évaluation", "role": "chef_atelier", "groups": ["vp", "vu"]}


def load_cases(limit: int | None) -> list[dict]:
    cases = [json.loads(l) for l in (DATASET / "cases.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    return cases[:limit] if limit else cases


def pct(x: list[bool]) -> float | None:
    return round(100 * sum(x) / len(x), 1) if x else None


def p95(xs: list[float]) -> float | None:
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(0.95 * (len(xs) - 1))))]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    ap.add_argument("--retrieval-only", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from PIL import Image

    from autodoc.api.services import Services
    from autodoc.figures.store import IMAGE_VEC
    from autodoc.schemas import AskRequest, User
    from build_dataset import light_of  # noqa: E402  (same folder)

    svc = Services.build()
    user = User(**CHEF)
    cases = load_cases(args.limit)
    run = args.out or datetime.now().strftime("v2_%Y%m%d_%H%M")
    out = ROOT / "eval" / "results" / run
    out.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------- phase 1
    retrieval_rows = []
    for c in cases:
        img = Image.open(DATASET / c["image"]).convert("RGB")
        from autodoc.vision.localize import pictogram_queries

        best = {}
        for vec in svc.clip.embed_images([img] + pictogram_queries(img)):   # same queries as the pipeline
            for h in svc.figures.search(vec, user.groups, using=IMAGE_VEC, limit=5, element_type="picto"):
                if h.figure.element_id not in best or h.score > best[h.figure.element_id].score:
                    best[h.figure.element_id] = h
        hits = sorted(best.values(), key=lambda h: -h.score)[:5]
        expected = {tuple(p) for p in c["expected_pages"]}
        vehicle = c.get("vehicle_model")
        tags = [vehicle] if vehicle else None
        mm, _, _, _ = svc.multimodal.retrieve(c["question"], user, None, _Prepared(img), tags, None)
        txt = svc.store.search(svc.embedder.embed_query(c["question"]), user.groups, limit=20, vehicle_tags=tags)
        row = {
            "id": c["id"], "category": c["category"], "condition": c["condition"], "light": c["light"],
            "top1_picto": hits[0].figure.element_id if hits else None,
            "top1_score": round(hits[0].score, 3) if hits else None,
            "picto_source@5": c["source_picto"] in [h.figure.element_id for h in hits] if c["source_picto"] else None,
            "picto_light@5": any(light_of(h.figure.caption) == c["light"] for h in hits) if c["light"] else None,
            "page_hit@5_multimodal": bool(expected & {(p.chunk.document_id, p.chunk.page_number) for p in mm[:5]}) if expected else None,
            "page_hit@5_text_only": bool(expected & {(p.chunk.document_id, p.chunk.page_number) for p in txt[:5]}) if expected else None,
        }
        retrieval_rows.append(row)
        print(f"[retrieval] {c['id']}: light@5={row['picto_light@5']} page mm={row['page_hit@5_multimodal']} "
              f"txt={row['page_hit@5_text_only']}", flush=True)

    # ---------------------------------------------------------------- phase 2
    rows = []
    if not args.retrieval_only:
        for c in cases:
            image = (DATASET / c["image"]).read_bytes()
            req = AskRequest(question=c["question"], vehicle_model=c.get("vehicle_model"))
            expected = {tuple(p) for p in c["expected_pages"]}
            for mode in ("multimodal", "text_only"):
                t = time.perf_counter()
                try:
                    r = svc.multimodal.answer(req, user, image if mode == "multimodal" else None)
                    err = None
                except Exception as exc:  # a failure is a result, not a crash of the evaluation
                    r, err = None, f"{type(exc).__name__}: {exc}"
                cited = {(x.document_id, x.page) for x in r.citations} if r else set()
                colours = [v.couleur.lower() for v in (r.visual_analysis.voyants if r and r.visual_analysis else [])]
                rows.append({
                    "id": c["id"], "category": c["category"], "condition": c["condition"], "mode": mode,
                    "light": c["light"], "status": r.status if r else "error", "error": err,
                    "status_ok": (r.status in c["expected_status"]) if r else False,
                    "cited_expected_page": bool(cited & expected) if (r and r.status == "answered" and expected) else None,
                    "answered_wrong_page": bool(r and r.status == "answered" and expected and not (cited & expected)),
                    "colour_ok": (c["expected_colour"] in colours) if (mode == "multimodal" and c["expected_colour"] and r) else None,
                    "n_citations": len(r.citations) if r else 0, "model_calls": r.model_calls if r else 0,
                    "latency_s": round(time.perf_counter() - t, 1),
                    "answer": (r.answer[:300] if r else ""),
                    "observations": " | ".join(r.visual_observations)[:300] if r else "",
                })
                print(f"[answer] {c['id']} {mode}: {rows[-1]['status']} ok={rows[-1]['status_ok']} "
                      f"page={rows[-1]['cited_expected_page']} {rows[-1]['latency_s']}s", flush=True)

    # ---------------------------------------------------------------- metrics
    metrics = {"run": run, "cases": len(cases), "retrieval": {}, "answers": {}}
    by_cat = defaultdict(list)
    for r in retrieval_rows:
        by_cat[r["category"]].append(r)
    for cat, rs in sorted(by_cat.items()) + [("ALL", retrieval_rows)]:
        metrics["retrieval"][cat] = {
            "n": len(rs),
            "picto_source_recall@5_%": pct([r["picto_source@5"] for r in rs if r["picto_source@5"] is not None]),
            "picto_light_recall@5_%": pct([r["picto_light@5"] for r in rs if r["picto_light@5"] is not None]),
            "page_hit@5_multimodal_%": pct([r["page_hit@5_multimodal"] for r in rs if r["page_hit@5_multimodal"] is not None]),
            "page_hit@5_text_only_%": pct([r["page_hit@5_text_only"] for r in rs if r["page_hit@5_text_only"] is not None]),
        }
    if rows:
        groups = defaultdict(list)
        for r in rows:
            groups[(r["category"], r["mode"])].append(r)
            groups[("ALL", r["mode"])].append(r)
        for (cat, mode), rs in sorted(groups.items()):
            lat = [r["latency_s"] for r in rs if r["status"] != "error"]
            metrics["answers"][f"{cat}/{mode}"] = {
                "n": len(rs),
                "status_ok_%": pct([r["status_ok"] for r in rs]),
                "answered_%": pct([r["status"] == "answered" for r in rs]),
                "cited_expected_page_%_of_answered": pct([r["cited_expected_page"] for r in rs if r["cited_expected_page"] is not None]),
                "answered_wrong_page": sum(r["answered_wrong_page"] for r in rs),
                "colour_accuracy_%": pct([r["colour_ok"] for r in rs if r["colour_ok"] is not None]),
                "errors": sum(r["status"] == "error" for r in rs),
                "latency_median_s": round(statistics.median(lat), 1) if lat else None,
                "latency_p95_s": p95(lat),
            }

    _write_csv(out / "retrieval.csv", retrieval_rows)
    if rows:
        _write_csv(out / "results.csv", rows)
    (out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "report.md").write_text(_report(metrics, svc), encoding="utf-8")
    print(f"results -> {out}")
    svc.store.close()
    return 0


class _Prepared:
    """Minimal stand-in for PreparedImage in the retrieval-only phase (no VLM call)."""

    def __init__(self, image):
        self.image = image


def _write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _report(m: dict, svc) -> str:
    s = svc.settings
    lines = [f"# V2 multimodal evaluation — run `{m['run']}`", "",
             f"Cases: {m['cases']} (synthetic images built from real manual pictograms, see eval/build_dataset.py).",
             f"VLM: `{s.vlm_model}` (Ollama) · answer model: `{s.answer_model_v2 or s.vlm_model}` · "
             f"embeddings: `{s.embedding_model}` + CLIP ViT-B/32", "",
             "## Retrieval (no generative model)", "",
             "| category | n | picto source R@5 | picto same-light R@5 | page hit@5 multimodal | page hit@5 text-only |",
             "|---|---:|---:|---:|---:|---:|"]
    for cat, v in m["retrieval"].items():
        lines.append(f"| {cat} | {v['n']} | {v['picto_source_recall@5_%']} | {v['picto_light_recall@5_%']} | "
                     f"{v['page_hit@5_multimodal_%']} | {v['page_hit@5_text_only_%']} |")
    if m["answers"]:
        lines += ["", "## Full answers (VLM + LLM)", "",
                  "| category / mode | n | status OK % | answered % | cited expected page % | answered on a wrong page | colour % | errors | latency median / p95 (s) |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
        for k, v in m["answers"].items():
            lines.append(f"| {k} | {v['n']} | {v['status_ok_%']} | {v['answered_%']} | "
                         f"{v['cited_expected_page_%_of_answered']} | {v['answered_wrong_page']} | {v['colour_accuracy_%']} | "
                         f"{v['errors']} | {v['latency_median_s']} / {v['latency_p95_s']} |")
    lines += ["", "Values are observed on this run only (percentages over the cases where the metric applies, "
              "`None` = not applicable). They are not guarantees."]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.exit(main())
