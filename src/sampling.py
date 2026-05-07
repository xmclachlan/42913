from __future__ import annotations

import random
from collections import defaultdict

import networkx as nx


def _all_missing_directed_pairs(graph: nx.DiGraph) -> list[tuple[int, int]]:
    nodes = list(graph.nodes())
    missing: list[tuple[int, int]] = []
    for u in nodes:
        for v in nodes:
            if u == v:
                continue
            if not graph.has_edge(u, v):
                missing.append((u, v))
    return missing


def sample_negative_edges_global(
    full_graph: nx.DiGraph,
    num_samples: int,
    seed: int = 42,
) -> list[tuple[int, int]]:
    """Sample directed non-edges (u, v) uniformly from missing links."""
    if num_samples <= 0:
        return []

    candidates = _all_missing_directed_pairs(full_graph)
    if not candidates:
        return []

    rng = random.Random(seed)
    k = min(num_samples, len(candidates))
    return rng.sample(candidates, k)


def sample_negative_edges_per_source(
    full_graph: nx.DiGraph,
    test_pos_edges: list[tuple[int, int]],
    neg_ratio: int = 10,
    seed: int = 42,
) -> dict[int, list[tuple[int, int]]]:
    """For each source in test positives, sample negatives for ranking."""
    if neg_ratio <= 0:
        raise ValueError("neg_ratio must be > 0")

    rng = random.Random(seed)

    pos_by_source: dict[int, list[int]] = defaultdict(list)
    for u, v in test_pos_edges:
        pos_by_source[u].append(v)

    all_nodes = list(full_graph.nodes())
    negatives_by_source: dict[int, list[tuple[int, int]]] = {}

    for u, pos_targets in pos_by_source.items():
        positives_set = set(pos_targets)
        candidate_vs = [
            v
            for v in all_nodes
            if v != u and (not full_graph.has_edge(u, v)) and (v not in positives_set)
        ]

        desired = neg_ratio * len(pos_targets)
        if not candidate_vs:
            negatives_by_source[u] = []
            continue

        k = min(desired, len(candidate_vs))
        sampled_vs = rng.sample(candidate_vs, k)
        negatives_by_source[u] = [(u, v) for v in sampled_vs]

    return negatives_by_source
