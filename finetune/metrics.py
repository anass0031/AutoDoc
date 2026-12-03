"""Ranking metrics with binary relevance (a candidate is relevant if it is on the source page)."""

from __future__ import annotations

import math


def ndcg_at_k(rels: list[int], k: int = 5) -> float:
    dcg = sum(r / math.log2(i + 2) for i, r in enumerate(rels[:k]))
    ideal = sorted(rels, reverse=True)[:k]
    idcg = sum(r / math.log2(i + 2) for i, r in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def mrr_at_k(rels: list[int], k: int = 10) -> float:
    for i, r in enumerate(rels[:k]):
        if r:
            return 1.0 / (i + 1)
    return 0.0


def recall_at_k(rels: list[int], k: int = 5, total_relevant: int | None = None) -> float:
    """Share of relevant candidates found in the top k (relevant = on the source page)."""
    total = total_relevant if total_relevant is not None else sum(rels)
    return min(1.0, sum(rels[:k]) / total) if total else 0.0


def hit_at_k(rels: list[int], k: int = 5) -> float:
    return 1.0 if any(rels[:k]) else 0.0
