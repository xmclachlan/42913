from __future__ import annotations

from typing import Callable, Sequence

ScoreFn = Callable[[Sequence[tuple[int, int]]], dict[tuple[int, int], float]]


def rank_candidates_by_source(
    candidates_by_source: dict[int, list[int]],
    score_lookup: dict[tuple[int, int], float],
) -> dict[int, list[tuple[int, float]]]:
    """Return ranked candidate lists per source: [(target, score), ...]."""
    ranked: dict[int, list[tuple[int, float]]] = {}

    for u, targets in candidates_by_source.items():
        scored = [(v, score_lookup.get((u, v), 0.0)) for v in targets]
        scored.sort(key=lambda x: x[1], reverse=True)
        ranked[u] = scored

    return ranked


def top_k_predictions(
    ranked_by_source: dict[int, list[tuple[int, float]]],
    k: int = 10,
) -> dict[int, list[int]]:
    """Extract Top-K targets per source."""
    if k <= 0:
        raise ValueError("k must be > 0")
    return {u: [v for v, _score in ranked[:k]] for u, ranked in ranked_by_source.items()}
