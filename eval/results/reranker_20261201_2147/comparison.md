| Configuration | nDCG@5 | MRR@10 | Recall@5 | Hit@5 | latence rerank médiane / p95 (ms) |
|---|---:|---:|---:|---:|---|
| A. sans reranker (`none`) | 0.6496 | 0.6631 | 0.7690 | 0.8426 | 0.0 / 0.0 |
| B. reranker initial (`original:published`) | 0.7531 | 0.7743 | 0.8655 | 0.9492 | 1823.1 / 2188.1 |
| C. reranker adapté (`finetuned:ft-20261201-185914-1f4fc796`) | 0.7738 | 0.8058 | 0.8697 | 0.9543 | 1833.3 / 2193.0 |

| Configuration | réponses (n) | répondu % | pertinence (page source citée) % | précision des citations % | latence médiane (s) |
|---|---:|---:|---:|---:|---:|
| A. sans reranker | 10 | 80.0 | 60.0 | 32.0 | 6.5 |
| B. reranker initial | 10 | 100.0 | 60.0 | 39.5 | 7.8 |
| C. reranker adapté | 10 | 100.0 | 70.0 | 49.5 | 6.9 |
