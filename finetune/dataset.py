"""Reranker adaptation dataset: (question, relevant passage, hard negative) triplets.

    python -m finetune.dataset generate      # LLM writes one question per sampled passage (resumable)
    python -m finetune.dataset build         # automatic verification, hard negatives, dedup, splits, export
    python -m finetune.dataset review-sample # CSV of 30 triplets per split for MANUAL verification
    python -m finetune.dataset apply-review  # apply the human verdicts written in those CSVs
    python -m finetune.dataset stats

Nothing is invented: every passage is a real chunk of an authorized manual; questions are written
by a local LLM and kept only if they pass the automatic checks below; the kept count is reported
as observed (it may be below the 800–1 500 target).

Automatic checks (Cahier des charges §9):
  form       French question, 6–25 words, ends with "?", no reference to "extrait/notice/page",
             does not copy the passage (< 50 % of its word 4-grams found in the passage)
  retrieval  BGE-M3 finds the source page in its top 20 within the split's manuals
  negative   hard negative = best BGE-M3 result outside the source page, same split, different text
  dedup      exact and near-duplicate questions (BGE-M3 cosine > 0.95) removed
  conflicts  identical questions pointing to different pages are removed (contradictory labels)
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import random
import re
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from autodoc.config import get_settings  # noqa: E402

log = logging.getLogger("finetune.dataset")
DATA = ROOT / "data" / "reranker"
RAW = DATA / "generated_questions.jsonl"
DATASET_VERSION = "dataset_v1"
OUT = DATA / DATASET_VERSION
FORBIDDEN = ("extrait", "notice", "page", "passage", "document", "texte ci")


def load_config() -> dict:
    return yaml.safe_load((ROOT / "config" / "reranker.yaml").read_text(encoding="utf-8"))


def split_of(cfg: dict) -> dict[str, str]:
    return {doc: split for split, docs in cfg["splits"].items() for doc in docs}


class GeneratedQuestion(BaseModel):
    model_config = ConfigDict(json_schema_extra=lambda s: s.__setitem__("required", list(s["properties"])))
    usable: bool = Field(description="false si l'extrait ne contient aucune information technique utile")
    question: str = Field(description="la question du mécanicien, en français")


# ---------------------------------------------------------------- utilities
def norm(text: str) -> str:
    t = unicodedata.normalize("NFKD", text.lower().replace("’", "'"))
    t = "".join(c for c in t if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]+", " ", t).strip()


def copy_ratio(question: str, passage: str, n: int = 4) -> float:
    q, p = norm(question).split(), norm(passage)
    grams = [" ".join(q[i:i + n]) for i in range(len(q) - n + 1)]
    return sum(g in p for g in grams) / len(grams) if grams else 0.0


def form_check(question: str, passage: str) -> str | None:
    q = question.strip()
    words = q.split()
    if not q.endswith("?"):
        return "no_question_mark"
    if not 6 <= len(words) <= 25:
        return "length"
    if any(f in norm(q) for f in FORBIDDEN):
        return "mentions_source"
    if copy_ratio(q, passage) >= 0.5:
        return "copies_passage"
    return None


def usable_chunk(c, cfg: dict) -> bool:
    if len(c.text) < cfg["dataset"]["min_passage_chars"]:
        return False
    sec = (c.section or "").upper()
    if any(s in sec for s in cfg["dataset"]["skip_sections"]):
        return False
    letters = sum(ch.isalpha() for ch in c.text)
    return letters / max(len(c.text), 1) > 0.6 and c.text.count("→") < 8   # index/TOC pages are arrows + numbers


def _store():
    from autodoc.embeddings import get_embedder
    from autodoc.registry import DocumentRegistry
    from autodoc.vectorstore import QdrantStore

    s = get_settings()
    return s, QdrantStore(s), get_embedder(), DocumentRegistry(s.registry_path)


# ---------------------------------------------------------------- generate
def cmd_generate(args) -> int:
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_ollama import ChatOllama

    cfg = load_config()
    s, store, _, registry = _store()
    spec = yaml.safe_load((ROOT / "prompts" / f"{cfg['dataset']['question_prompt']}.yaml").read_text(encoding="utf-8"))
    chain = ChatPromptTemplate.from_messages([("system", spec["system"]), ("human", spec["human"])]) | ChatOllama(
        model=cfg["dataset"]["generator_model"], base_url=s.ollama_base_url, temperature=0.3, num_ctx=4096,
        keep_alive="30m", client_kwargs={"timeout": 180}).with_structured_output(GeneratedQuestion, method="json_schema")
    DATA.mkdir(parents=True, exist_ok=True)
    done = set()
    if RAW.exists():
        done = {json.loads(l)["chunk_id"] for l in RAW.read_text(encoding="utf-8").splitlines() if l.strip()}
    per_doc = args.per_doc or cfg["dataset"]["target_per_document"]
    rng = random.Random(cfg["dataset"]["seed"])
    docs = [d for d in split_of(cfg) if not args.only or d in args.only]
    with open(RAW, "a", encoding="utf-8") as fh:
        for doc in docs:
            rec = registry.get(doc)
            if rec is None:
                print(f"[skip] {doc}: not registered", flush=True)
                continue
            chunks = sorted((c for c in store.iter_document(doc) if usable_chunk(c, cfg)), key=lambda c: c.element_id)
            rng_doc = random.Random(f"{cfg['dataset']['seed']}-{doc}")
            sample = rng_doc.sample(chunks, min(per_doc, len(chunks)))
            todo = [c for c in sample if c.chunk_id not in done]
            print(f"[{doc}] {len(chunks)} usable chunks, sample {len(sample)}, to generate {len(todo)}", flush=True)
            for i, c in enumerate(todo, 1):
                for attempt in range(3):
                    try:
                        t0 = time.perf_counter()
                        g = chain.invoke({"vehicle": f"{c.vehicle_brand} {c.vehicle_model}", "section": c.section or "-",
                                          "passage": c.text.replace("{", "(").replace("}", ")")[:1800]})
                        break
                    except Exception as exc:  # Ollama restarts: wait and retry
                        print(f"   retry {attempt + 1} after error: {type(exc).__name__}", flush=True)
                        time.sleep(20 * (attempt + 1))
                else:
                    continue
                row = {"chunk_id": c.chunk_id, "element_id": c.element_id, "document_id": doc,
                       "usable": g.usable, "question": g.question.strip(), "generator": cfg["dataset"]["generator_model"],
                       "prompt_version": spec["version"], "seconds": round(time.perf_counter() - t0, 2)}
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()
                if i % 25 == 0:
                    print(f"   {doc}: {i}/{len(todo)}", flush=True)
    store.close()
    return 0


# ---------------------------------------------------------------- build
def cmd_build(args) -> int:
    from qdrant_client import models

    cfg = load_config()
    s, store, embedder, registry = _store()
    split_docs = cfg["splits"]
    doc_split = split_of(cfg)
    rows = [json.loads(l) for l in RAW.read_text(encoding="utf-8").splitlines() if l.strip()]
    stats = Counter(generated=len(rows))
    k = cfg["dataset"]["retrieval_check_top_k"]
    examples: list[dict] = []
    chunk_cache: dict[str, object] = {}

    def chunk(element_id):
        if element_id not in chunk_cache:
            chunk_cache[element_id] = store.get_chunk(element_id)
        return chunk_cache[element_id]

    qvecs = embedder.embed_documents([r["question"] for r in rows]) if rows else []
    for r, qv in zip(rows, qvecs):
        if not r["usable"]:
            stats["rejected_unusable"] += 1
            continue
        pos = chunk(r["element_id"])
        if pos is None:
            stats["rejected_missing_chunk"] += 1
            continue
        reason = form_check(r["question"], pos.text)
        if reason:
            stats[f"rejected_form_{reason}"] += 1
            continue
        split = doc_split[r["document_id"]]
        flt = models.Filter(must=[models.FieldCondition(key="document_id", match=models.MatchAny(any=split_docs[split]))])
        hits = store.client.query_points(store.collection, query=qv, query_filter=flt, limit=k, with_payload=True).points
        ranks = [i for i, h in enumerate(hits, 1)
                 if h.payload["document_id"] == pos.document_id and h.payload["page_number"] == pos.page_number]
        if not ranks:
            stats["rejected_retrieval_not_in_top20"] += 1
            continue
        neg = next((h for h in hits if not (h.payload["document_id"] == pos.document_id
                                            and h.payload["page_number"] == pos.page_number)
                    and h.payload["content_hash"] != pos.content_hash and len(h.payload["text"]) > 100
                    and pos.text[:80] not in h.payload["text"]), None)
        if neg is None:
            stats["rejected_no_hard_negative"] += 1
            continue
        from autodoc.ingestion.chunker import embedding_text
        from autodoc.schemas import Chunk

        examples.append({
            "id": hashlib.sha1(f"{r['element_id']}|{r['question']}".encode()).hexdigest()[:12],
            "split": split, "question": r["question"], "relevant_passage": pos.text,
            "hard_negative_passage": neg.payload["text"],
            # exact reranker inputs (vehicle + section header + text, as scored at inference)
            "relevant_input": embedding_text(pos), "negative_input": embedding_text(Chunk(**neg.payload)),
            "document_id": pos.document_id,
            "vehicle_model": pos.vehicle_model, "page_number": pos.page_number,
            "positive_element_id": pos.element_id, "negative_element_id": neg.payload["element_id"],
            "negative_document_id": neg.payload["document_id"], "negative_page": neg.payload["page_number"],
            "source_rank_bge": ranks[0], "generator": r["generator"], "prompt_version": r["prompt_version"],
            "manual_verdict": None, "_qvec": qv,
        })
    # exact duplicates and contradictory labels
    by_q = defaultdict(list)
    for e in examples:
        by_q[norm(e["question"])].append(e)
    kept = []
    for q, es in by_q.items():
        pages = {(e["document_id"], e["page_number"]) for e in es}
        if len(pages) > 1:
            stats["rejected_conflicting_labels"] += len(es)
            continue
        kept.append(es[0])
        stats["rejected_exact_duplicate"] += len(es) - 1
    # near duplicates within a split
    final = []
    thr = cfg["dataset"]["near_duplicate_cosine"]
    for split in split_docs:
        es = [e for e in kept if e["split"] == split]
        mat = np.array([e["_qvec"] for e in es]) if es else np.zeros((0, 1))
        keep_mask = [True] * len(es)
        for i in range(len(es)):
            if not keep_mask[i]:
                continue
            sims = mat[i + 1:] @ mat[i] if i + 1 < len(es) else []
            for j, sim in enumerate(sims, start=i + 1):
                if sim > thr:
                    keep_mask[j] = False
        stats["rejected_near_duplicate"] += keep_mask.count(False)
        final += [e for e, k_ in zip(es, keep_mask) if k_]
    OUT.mkdir(parents=True, exist_ok=True)
    counts = {}
    hashes = {}
    for split in split_docs:
        es = [{k_: v for k_, v in e.items() if k_ != "_qvec"} for e in final if e["split"] == split]
        path = OUT / f"{split}.jsonl"
        with open(path, "w", encoding="utf-8") as fh:
            for e in es:
                fh.write(json.dumps(e, ensure_ascii=False) + "\n")
        counts[split] = len(es)
        hashes[split] = hashlib.sha256(path.read_bytes()).hexdigest()
    stats["kept"] = len(final)
    manifest = {
        "version": DATASET_VERSION, "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "counts": counts, "total": sum(counts.values()), "target_range": [800, 1500],
        "splits": split_docs, "sha256": hashes, "funnel": dict(stats),
        "generator_model": cfg["dataset"]["generator_model"], "question_prompt": cfg["dataset"]["question_prompt"],
        "embedding_model": s.embedding_model, "checks": ["form", "bge_top20", "hard_negative", "dedup", "conflicts"],
        "manual_verification": "pending (see review CSVs)",
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"counts": counts, "total": manifest["total"], "funnel": dict(stats)}, ensure_ascii=False, indent=1))
    store.close()
    return 0


def read_split(split: str) -> list[dict]:
    p = OUT / f"{split}.jsonl"
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.exists() else []


# ---------------------------------------------------------------- manual review
def cmd_review_sample(args) -> int:
    cfg = load_config()
    n = cfg["dataset"]["manual_sample_per_split"]
    for split in cfg["splits"]:
        es = read_split(split)
        sample = random.Random(f"review-{split}").sample(es, min(n, len(es)))
        path = OUT / f"manual_review_{split}.csv"
        with open(path, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.writer(fh, delimiter=";")
            w.writerow(["id", "question", "relevant_passage", "hard_negative_passage", "document_id", "page_number",
                        "verdict (valide/invalide)", "commentaire"])
            for e in sample:
                w.writerow([e["id"], e["question"], e["relevant_passage"], e["hard_negative_passage"],
                            e["document_id"], e["page_number"], "", ""])
        print(f"{path} ({len(sample)} triplets to check by hand)")
    return 0


def cmd_apply_review(args) -> int:
    cfg = load_config()
    summary = {}
    for split in cfg["splits"]:
        path = OUT / f"manual_review_{split}.csv"
        if not path.exists():
            continue
        with open(path, encoding="utf-8-sig") as fh:
            verdicts = {r["id"]: r["verdict (valide/invalide)"].strip().lower() for r in csv.DictReader(fh, delimiter=";")}
        filled = {k: v for k, v in verdicts.items() if v in ("valide", "invalide")}
        es = read_split(split)
        for e in es:
            if e["id"] in filled:
                e["manual_verdict"] = filled[e["id"]]
        kept = [e for e in es if e.get("manual_verdict") != "invalide"]
        with open(OUT / f"{split}.jsonl", "w", encoding="utf-8") as fh:
            for e in kept:
                fh.write(json.dumps(e, ensure_ascii=False) + "\n")
        summary[split] = {"reviewed": len(filled), "valid": sum(v == "valide" for v in filled.values()),
                          "removed": len(es) - len(kept)}
    mpath = OUT / "manifest.json"
    m = json.loads(mpath.read_text(encoding="utf-8"))
    m["manual_verification"] = summary or "pending (see review CSVs)"
    m["counts"] = {sp: len(read_split(sp)) for sp in cfg["splits"]}
    m["total"] = sum(m["counts"].values())
    mpath.write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return 0


def cmd_stats(args) -> int:
    m = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
    print(json.dumps(m, ensure_ascii=False, indent=1))
    return 0


def main(argv=None) -> int:
    logging.basicConfig(level=logging.WARNING)
    ap = argparse.ArgumentParser(prog="finetune.dataset")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("generate"); p.add_argument("--per-doc", type=int); p.add_argument("--only", nargs="*")
    p.set_defaults(func=cmd_generate)
    sub.add_parser("build").set_defaults(func=cmd_build)
    sub.add_parser("review-sample").set_defaults(func=cmd_review_sample)
    sub.add_parser("apply-review").set_defaults(func=cmd_apply_review)
    sub.add_parser("stats").set_defaults(func=cmd_stats)
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
