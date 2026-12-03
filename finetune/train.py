"""Fine-tune the multilingual cross-encoder reranker on the AutoDoc triplets.

    python -m finetune.train [--epochs 3] [--lr 2e-5] [--batch-size 16] [--max-steps N]

* model:      cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 (multilingual, 118 M parameters)
* data:       data/reranker/dataset_v1/{train,validation}.jsonl — pairs (q, positive, 1), (q, hard negative, 0)
* loss:       binary cross-entropy on the logit; AdamW + linear warm-up
* validation: after every epoch — loss, pairwise accuracy, and nDCG@5 / MRR@10 when reranking the
              BGE-M3 top-20 candidates of the validation questions
* checkpoints: models/reranker/finetuned/runs/<run>/epoch_<n>/ ; best epoch (validation nDCG@5)
              copied to models/reranker/finetuned/<version>/ and recorded in CURRENT
* tracking:   MLflow (sqlite:///mlflow.db or MLFLOW_TRACKING_URI, experiment "autodoc-reranker")
* device:     CUDA when available, CPU otherwise (this machine: CPU build of PyTorch)
"""

from __future__ import annotations

import argparse
import os
import hashlib
import json
import math
import random
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from finetune.candidates import build_candidates  # noqa: E402
from finetune.dataset import OUT as DATASET_DIR  # noqa: E402
from finetune.dataset import load_config, read_split  # noqa: E402
from finetune.metrics import mrr_at_k, ndcg_at_k  # noqa: E402

MODELS = ROOT / "models" / "reranker" / "finetuned"


def mlflow_metrics(d: dict) -> dict:
    """MLflow metric names may not contain '@' (val_ndcg@5 -> val_ndcg_at_5)."""
    return {k.replace("@", "_at_"): v for k, v in d.items() if isinstance(v, (int, float))}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pairs_of(examples: list[dict]) -> list[tuple[str, str, float]]:
    out = []
    for e in examples:
        out.append((e["question"], e.get("relevant_input") or e["relevant_passage"], 1.0))
        out.append((e["question"], e.get("negative_input") or e["hard_negative_passage"], 0.0))
    return out


@torch.no_grad()
def score_pairs(model, tok, pairs, device, max_length, batch_size=32) -> list[float]:
    model.eval()
    out: list[float] = []
    for i in range(0, len(pairs), batch_size):
        b = pairs[i:i + batch_size]
        enc = tok([p[0] for p in b], [p[1] for p in b], truncation=True, max_length=max_length,
                  padding=True, return_tensors="pt").to(device)
        out += model(**enc).logits.view(-1).float().cpu().tolist()
    return out


def validate(model, tok, val_pairs, val_cands, device, max_length) -> dict:
    logits = score_pairs(model, tok, val_pairs, device, max_length)
    labels = [p[2] for p in val_pairs]
    loss = float(torch.nn.functional.binary_cross_entropy_with_logits(torch.tensor(logits), torch.tensor(labels)))
    acc = float(np.mean([logits[i] > logits[i + 1] for i in range(0, len(logits), 2)])) if logits else 0.0
    ndcgs, mrrs = [], []
    for q in val_cands:
        scores = score_pairs(model, tok, [(q["question"], c["text"], 0) for c in q["candidates"]], device, max_length)
        rels = [c["relevant"] for _, c in sorted(zip(scores, q["candidates"]), key=lambda sc: -sc[0])]
        ndcgs.append(ndcg_at_k(rels, 5))
        mrrs.append(mrr_at_k(rels, 10))
    return {"val_loss": round(loss, 4), "val_pair_accuracy": round(acc, 4),
            "val_ndcg@5": round(float(np.mean(ndcgs)), 4) if ndcgs else 0.0,
            "val_mrr@10": round(float(np.mean(mrrs)), 4) if mrrs else 0.0}


def main(argv=None) -> int:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    cfg = load_config()
    tc = dict(cfg["training"])
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=tc["epochs"])
    ap.add_argument("--lr", type=float, default=tc["learning_rate"])
    ap.add_argument("--batch-size", type=int, default=tc["batch_size"])
    ap.add_argument("--max-steps", type=int, default=None, help="debug: stop after N optimisation steps")
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args(argv)
    tc.update(epochs=args.epochs, learning_rate=args.lr, batch_size=args.batch_size)

    set_seed(tc["seed"])
    device = ("cuda" if torch.cuda.is_available() else "cpu") if tc["device"] == "auto" else tc["device"]
    train, val = read_split("train"), read_split("validation")
    if not train or not val:
        raise SystemExit("empty dataset: run `python -m finetune.dataset generate` then `build`")
    manifest = json.loads((DATASET_DIR / "manifest.json").read_text(encoding="utf-8"))
    train_pairs, val_pairs = pairs_of(train), pairs_of(val)
    val_cands = build_candidates(val, cfg["splits"]["validation"], cfg["evaluation"]["candidates_top_k"])

    tok = AutoTokenizer.from_pretrained(tc["base_model"])
    model = AutoModelForSequenceClassification.from_pretrained(tc["base_model"], num_labels=1).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=tc["learning_rate"], weight_decay=tc["weight_decay"])
    steps_per_epoch = math.ceil(len(train_pairs) / tc["batch_size"])
    total = steps_per_epoch * tc["epochs"] if not args.max_steps else min(args.max_steps, steps_per_epoch * tc["epochs"])
    sched = get_linear_schedule_with_warmup(opt, int(tc["warmup_ratio"] * total), total)
    loss_fn = torch.nn.BCEWithLogitsLoss()

    run = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = MODELS / "runs" / run
    run_dir.mkdir(parents=True, exist_ok=True)
    data_hash = hashlib.sha256(json.dumps(manifest["sha256"], sort_keys=True).encode()).hexdigest()[:8]
    version = f"ft-{run}-{data_hash}"

    mlf = None
    if not args.no_mlflow:
        import mlflow

        mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"))
        mlflow.set_experiment("autodoc-reranker")
        mlf = mlflow.start_run(run_name=version)
        mlflow.log_params({**{k: v for k, v in tc.items()}, "device": device, "dataset_version": manifest["version"],
                           "dataset_sha": data_hash, "train_examples": len(train), "val_examples": len(val),
                           "train_pairs": len(train_pairs)})

    history = []
    base = validate(model, tok, val_pairs, val_cands, device, tc["max_length"])
    history.append({"epoch": 0, **base})
    print(f"[epoch 0] (base model) {base}", flush=True)
    if mlf:
        import mlflow

        mlflow.log_metrics(mlflow_metrics(base), step=0)
    best = {"epoch": 0, **base}
    step = 0
    t_start = time.perf_counter()
    for epoch in range(1, tc["epochs"] + 1):
        model.train()
        random.shuffle(train_pairs)
        running = []
        for i in range(0, len(train_pairs), tc["batch_size"]):
            b = train_pairs[i:i + tc["batch_size"]]
            enc = tok([p[0] for p in b], [p[1] for p in b], truncation=True, max_length=tc["max_length"],
                      padding=True, return_tensors="pt").to(device)
            logits = model(**enc).logits.view(-1)
            loss = loss_fn(logits, torch.tensor([p[2] for p in b], device=device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            running.append(loss.item())
            step += 1
            if step % 20 == 0:
                print(f"  epoch {epoch} step {step}/{total} loss {np.mean(running[-20:]):.4f}", flush=True)
            if args.max_steps and step >= args.max_steps:
                break
        metrics = validate(model, tok, val_pairs, val_cands, device, tc["max_length"])
        metrics["train_loss"] = round(float(np.mean(running)), 4) if running else None
        history.append({"epoch": epoch, **metrics})
        print(f"[epoch {epoch}] {metrics}", flush=True)
        ckpt = run_dir / f"epoch_{epoch}"
        model.save_pretrained(ckpt)
        tok.save_pretrained(ckpt)
        if mlf:
            import mlflow

            mlflow.log_metrics(mlflow_metrics(metrics), step=epoch)
        if metrics["val_ndcg@5"] > best["val_ndcg@5"]:
            best = {"epoch": epoch, **metrics}
        if args.max_steps and step >= args.max_steps:
            break
    train_seconds = round(time.perf_counter() - t_start, 1)

    record = {"version": version, "base_model": tc["base_model"], "dataset_version": manifest["version"],
              "dataset_sha256": manifest["sha256"], "hyperparameters": tc, "device": device,
              "best_epoch": best["epoch"], "best_validation": best, "history": history,
              "train_seconds": train_seconds, "created": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    if best["epoch"] == 0:
        record["note"] = "no epoch improved validation nDCG@5 over the base model; the base weights are kept"
    target = MODELS / version
    src = run_dir / f"epoch_{best['epoch']}" if best["epoch"] else None
    if src is None:
        model_base = AutoModelForSequenceClassification.from_pretrained(tc["base_model"], num_labels=1)
        model_base.save_pretrained(target)
        tok.save_pretrained(target)
    else:
        shutil.copytree(src, target, dirs_exist_ok=True)
    (target / "autodoc_reranker.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    (MODELS / "CURRENT").write_text(version, encoding="utf-8")
    (run_dir / "history.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    if mlf:
        import mlflow

        mlflow.log_metrics(mlflow_metrics({"best_epoch": best["epoch"], "train_seconds": train_seconds}))
        mlflow.log_artifact(str(target / "autodoc_reranker.json"))
        mlflow.set_tag("model_dir", str(target))
        mlflow.end_run()
    print(json.dumps({"version": version, "best": best, "train_seconds": train_seconds}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
