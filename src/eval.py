from __future__ import annotations

from dataclasses import dataclass


@dataclass
class EvalResult:
    algorithm: str
    k: int
    macro_precision_at_k: float
    micro_precision_at_k: float
    num_sources: int
    num_test_pos_edges: int


def precision_at_k_per_source(
    topk_by_source: dict[int, list[int]],
    true_pos_by_source: dict[int, set[int]],
    k: int,
) -> dict[int, float]:
    """Compute per-source Precision@K."""
    if k <= 0:
        raise ValueError("k must be > 0")

    per_source: dict[int, float] = {}
    for u, preds in topk_by_source.items():
        true_targets = true_pos_by_source.get(u, set())
        hits = len(set(preds[:k]) & true_targets)
        per_source[u] = hits / k
    return per_source


def aggregate_precision_metrics(
    per_source_p_at_k: dict[int, float],
    topk_by_source: dict[int, list[int]],
    true_pos_by_source: dict[int, set[int]],
    k: int,
) -> tuple[float, float]:
    """Return (macro_p@k, micro_p@k)."""
    if not per_source_p_at_k:
        return 0.0, 0.0

    macro = sum(per_source_p_at_k.values()) / len(per_source_p_at_k)

    total_hits = 0
    total_preds = 0
    for u, preds in topk_by_source.items():
        true_targets = true_pos_by_source.get(u, set())
        chosen = preds[:k]
        total_hits += len(set(chosen) & true_targets)
        total_preds += len(chosen)

    micro = (total_hits / total_preds) if total_preds else 0.0
    return macro, micro


def evaluate_topk(
    algorithm_name: str,
    topk_by_source: dict[int, list[int]],
    true_pos_by_source: dict[int, set[int]],
    k: int,
) -> EvalResult:
    """End-to-end Top-K precision evaluation."""
    per_source = precision_at_k_per_source(topk_by_source, true_pos_by_source, k)
    macro, micro = aggregate_precision_metrics(per_source, topk_by_source, true_pos_by_source, k)

    num_test_pos_edges = sum(len(vs) for vs in true_pos_by_source.values())
    return EvalResult(
        algorithm=algorithm_name,
        k=k,
        macro_precision_at_k=macro,
        micro_precision_at_k=micro,
        num_sources=len(topk_by_source),
        num_test_pos_edges=num_test_pos_edges,
    )
