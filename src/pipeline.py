from __future__ import annotations

from pathlib import Path

from src.data import load_wiki_vote_graph
from src.eval import EvalResult, evaluate_topk
from src.ranker import rank_candidates_by_source, top_k_predictions
from src.sampling import sample_negative_edges_per_source
from src.scores import (
    score_adamic_adar,
    score_common_neighbors,
    score_jaccard,
    score_personalized_pagerank,
)
from src.split import random_edge_split
from src.utils import group_test_edges_by_source, set_global_seed


def _get_scorer(name: str):
    scorers = {
        "common_neighbors": score_common_neighbors,
        "jaccard": score_jaccard,
        "adamic_adar": score_adamic_adar,
        "personalized_pagerank": score_personalized_pagerank,
    }
    if name not in scorers:
        raise ValueError(f"Unknown algorithm '{name}'. Supported: {sorted(scorers)}")
    return scorers[name]


def _build_candidates(
    test_pos_edges: list[tuple[int, int]],
    negatives_by_source: dict[int, list[tuple[int, int]]],
) -> tuple[dict[int, list[int]], list[tuple[int, int]]]:
    candidates_by_source: dict[int, list[int]] = {}

    pos_by_source = group_test_edges_by_source(test_pos_edges)
    for u, pos_targets in pos_by_source.items():
        candidates = list(pos_targets)
        for uu, vv in negatives_by_source.get(u, []):
            if uu == u:
                candidates.append(vv)
        candidates_by_source[u] = candidates

    all_pairs = [(u, v) for u, vs in candidates_by_source.items() for v in vs]
    return candidates_by_source, all_pairs


def run_single_experiment(
    data_path: str | Path,
    train_ratio: float,
    neg_ratio: int,
    k: int,
    seed: int,
    algorithms: list[str],
) -> list[EvalResult]:
    """Load data, split, sample negatives, score, rank, evaluate."""
    return run_single_experiment_for_k_values(
        data_path=data_path,
        train_ratio=train_ratio,
        neg_ratio=neg_ratio,
        k_values=[k],
        seed=seed,
        algorithms=algorithms,
    )


def run_single_experiment_for_k_values(
    data_path: str | Path,
    train_ratio: float,
    neg_ratio: int,
    k_values: list[int],
    seed: int,
    algorithms: list[str],
) -> list[EvalResult]:
    """Load data once, score once per algorithm, evaluate for all K values."""
    set_global_seed(seed)
    if not k_values:
        raise ValueError("k_values must not be empty")

    full_graph = load_wiki_vote_graph(data_path)
    split = random_edge_split(full_graph, train_ratio=train_ratio, seed=seed)

    negatives_by_source = sample_negative_edges_per_source(
        full_graph=full_graph,
        test_pos_edges=split.test_pos_edges,
        neg_ratio=neg_ratio,
        seed=seed,
    )

    candidates_by_source, candidate_pairs = _build_candidates(
        split.test_pos_edges,
        negatives_by_source,
    )
    true_pos_by_source = group_test_edges_by_source(split.test_pos_edges)

    ordered_k_values = sorted(set(k_values))
    results: list[EvalResult] = []
    for algorithm in algorithms:
        scorer = _get_scorer(algorithm)
        if algorithm == "personalized_pagerank":
            score_lookup = scorer(split.train_graph, candidate_pairs)
        else:
            score_lookup = scorer(split.train_graph, candidate_pairs, mode="out_in")

        ranked = rank_candidates_by_source(candidates_by_source, score_lookup)
        for k in ordered_k_values:
            topk = top_k_predictions(ranked, k=k)
            results.append(evaluate_topk(algorithm, topk, true_pos_by_source, k))

    return results


def run_multi_seed_experiments(
    data_path: str | Path,
    train_ratio: float,
    neg_ratio: int,
    k_values: list[int],
    seeds: list[int],
    algorithms: list[str],
) -> list[EvalResult]:
    """Run experiment grid and return all EvalResults.

    Efficiency note: for each seed, scores are computed once per algorithm and reused
    across all K values.
    """
    all_results: list[EvalResult] = []
    for seed in seeds:
        all_results.extend(
            run_single_experiment_for_k_values(
                data_path=data_path,
                train_ratio=train_ratio,
                neg_ratio=neg_ratio,
                k_values=k_values,
                seed=seed,
                algorithms=algorithms,
            )
        )
    return all_results
