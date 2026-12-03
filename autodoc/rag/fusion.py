"""Reciprocal Rank Fusion (Cormack et al., 2009): score(d) = Σ_lists 1 / (k + rank(d))."""

from __future__ import annotations

from collections.abc import Hashable, Sequence


def rrf(rankings: Sequence[Sequence[Hashable]], k: int = 60,
        weights: Sequence[float] | None = None) -> list[tuple[Hashable, float]]:
    """Fuse ranked lists of keys. Returns (key, score) sorted by descending score.

    A key appearing several times in one list only counts at its best rank, and
    the repetition does not push the following keys down.
    Ties keep the order of first appearance (stable)."""
    scores: dict[Hashable, float] = {}
    order: dict[Hashable, int] = {}
    weights = weights or [1.0] * len(rankings)
    for w, ranking in zip(weights, rankings):
        seen: set[Hashable] = set()
        for key in ranking:
            if key in seen:  # a duplicate neither counts twice nor consumes a rank
                continue
            seen.add(key)
            scores[key] = scores.get(key, 0.0) + w / (k + len(seen))
            order.setdefault(key, len(order))
    return sorted(scores.items(), key=lambda kv: (-kv[1], order[kv[0]]))
