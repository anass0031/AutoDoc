# V2.1 — reranker adaptation: dataset, training and comparison (L2.3, L2.4, L2.5)

Date: 2026-12-01 · all values observed on this machine (RTX 3060 6 GB, PyTorch CPU build, 32 GB RAM).
Raw outputs: `eval/results/reranker_20261201_2147/` (per_query.csv, answers.csv, metrics.json,
comparison.md, ranking_metrics.png) · MLflow: `sqlite:///mlflow.db`, experiments `autodoc-reranker`
and `autodoc-reranker-evaluation`.

## 1. Dataset (L2.3) — `data/reranker/dataset_v1/`

* Passages: real chunks of the 10 authorized manuals (identical to the index: same extraction and ids).
* Questions: one per sampled passage, written by `qwen2.5:7b` (Ollama) with `prompts/question_gen_v1.yaml`.
* Hard negative: best BGE-M3 result outside the source page, among the manuals of the same split.

| Funnel | Count |
|---|---:|
| questions generated (150 passages × 10 manuals) | 1 500 |
| rejected: passage without usable technical content (LLM `usable=false`) | 232 |
| rejected: BGE-M3 does not find the source page in its top 20 | 138 |
| rejected: question copies the passage (≥ 50 % of its word 4-grams) | 70 |
| rejected: question mentions "notice / extrait / page" | 69 |
| rejected: identical question pointing to different pages (contradictory labels) | 61 |
| rejected: near-duplicate question (cosine > 0.95) | 18 |
| rejected: length | 9 |
| **kept (verified automatically)** | **903** — inside the 800–1 500 target |

| Split (document level, no manual in two sets) | Manuals | Triplets |
|---|---|---:|
| train | Sandero 3, Sandero 2, Duster, Clio 5, Captur, Mégane E-Tech | 521 |
| validation | Sandero/Logan/Jogger, Trafic | 185 |
| test | Dokker, Kangoo (never seen in training) | 197 |

**Manual verification: pending.** `manual_review_{train,validation,test}.csv` contain 30 triplets per split to be
checked by a person (`python -m finetune.dataset apply-review` then applies the verdicts). The dataset is
therefore *automatically* verified; no human verdict is claimed.

## 2. Training (L2.4) — `python -m finetune.train`

| Item | Value |
|---|---|
| base model | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` (multilingual, 118 M) |
| pairs | 1 042 (521 × positive + hard negative) |
| loss / optimiser | BCE on logits, AdamW lr 2e-5, weight decay 0.01, linear warm-up 10 %, batch 16, max length 384 |
| epochs / seed / device | 3 / 42 / **CPU** (PyTorch CPU build) |
| training time | 3 784 s (63 min, including 4 validation passes) |

Validation (BGE-M3 top-20 candidates of the 185 validation questions):

| Epoch | val loss | pair accuracy | nDCG@5 | MRR@10 |
|---:|---:|---:|---:|---:|
| 0 (base model) | 1.696 | 0.649 | 0.672 | 0.658 |
| **1 (selected)** | 0.630 | 0.741 | **0.712** | **0.718** |
| 2 | 0.638 | 0.757 | 0.698 | 0.706 |
| 3 | 0.624 | 0.773 | 0.703 | 0.714 |

Pair accuracy keeps rising while ranking quality peaks at epoch 1: the best checkpoint by validation nDCG@5 is
kept (`models/reranker/finetuned/ft-20261201-185914-1f4fc796`, recorded in `CURRENT`, metadata in
`autodoc_reranker.json`).

## 3. Comparison on the held-out test set (L2.5) — `python -m finetune.evaluate`

Same 197 test questions and same BGE-M3 top-20 candidates for the three configurations; the source page is among
the 20 candidates for 100 % of the questions.

| Configuration | nDCG@5 | MRR@10 | Recall@5 | Hit@5 | rerank latency median / p95 |
|---|---:|---:|---:|---:|---|
| A. no reranker (BGE-M3 order) | 0.6496 | 0.6631 | 0.7690 | 0.8426 | — |
| B. original reranker | 0.7531 | 0.7743 | 0.8655 | 0.9492 | 1 823 / 2 188 ms |
| **C. adapted reranker** | **0.7738** | **0.8058** | **0.8697** | **0.9543** | 1 833 / 2 193 ms |

![ranking metrics](../eval/results/reranker_20261201_2147/ranking_metrics.png)

End-to-end answers (V1 text chain, `qwen2.5:7b`), first 10 test questions per configuration:

| Configuration | answered | answer relevance (source page cited) | citation precision | median latency |
|---|---:|---:|---:|---:|
| A | 80 % | 60 % | 32.0 % | 6.5 s |
| B | 100 % | 60 % | 39.5 % | 7.8 s |
| C | 100 % | 70 % | 49.5 % | 6.9 s |

### Reading the results

* Reranking is the larger gain: +0.10 nDCG@5 and +0.11 MRR@10 from A to B.
* The adaptation adds a smaller, consistent gain over the original reranker: +0.021 nDCG@5, +0.032 MRR@10,
  +0.004 Recall@5 on manuals never seen in training. On the validation set the gain was +0.040 nDCG@5.
* The answer-level numbers rest on 10 questions only: they are indicative, not statistically conclusive.
* Cost: ≈ 1.8 s per question on CPU to rerank 20 candidates (both cross-encoders have the same size).

## 4. Integration

`AUTODOC_RERANKER=none|original|finetuned` selects the configuration for `/ask`, `/v2/ask` and the V4 agent;
one model instance per process, CPU (GPU kept for Ollama). The version is reported in every answer
(`versions.reranker`, e.g. `finetuned:ft-20261201-185914-1f4fc796`) and in `/health`. V4 uses `finetuned` by default.

## 5. Reproduce

```bash
python -m finetune.dataset generate && python -m finetune.dataset build && python -m finetune.dataset review-sample
python -m finetune.train
python -m finetune.evaluate --answers 10
```

Seeds and configuration are in `config/reranker.yaml`; generated questions in
`data/reranker/generated_questions.jsonl`; dataset hashes in `dataset_v1/manifest.json`.
