from __future__ import annotations

import math
from collections import defaultdict
from typing import Sequence

import networkx as nx


ALLOWED_MODES = {"out_in", "out_out", "in_in", "in_out"}


def _neighbor_set(graph: nx.DiGraph, node: int, kind: str) -> set[int]:
    if kind == "out":
        return set(graph.successors(node))
    if kind == "in":
        return set(graph.predecessors(node))
    raise ValueError(f"Unsupported neighbor kind: {kind}")


def _resolve_mode(mode: str) -> tuple[str, str]:
    if mode not in ALLOWED_MODES:
        raise ValueError(f"mode must be one of {sorted(ALLOWED_MODES)}")
    left, right = mode.split("_")
    return left, right


def score_common_neighbors(
    train_graph: nx.DiGraph,
    pairs: Sequence[tuple[int, int]],
    mode: str = "out_in",
) -> dict[tuple[int, int], float]:
    """Score candidate pairs with directed common-neighbors heuristic."""
    left_mode, right_mode = _resolve_mode(mode)
    scores: dict[tuple[int, int], float] = {}

    for u, v in pairs:
        nu = _neighbor_set(train_graph, u, left_mode)
        nv = _neighbor_set(train_graph, v, right_mode)
        scores[(u, v)] = float(len(nu & nv))

    return scores


def score_jaccard(
    train_graph: nx.DiGraph,
    pairs: Sequence[tuple[int, int]],
    mode: str = "out_in",
) -> dict[tuple[int, int], float]:
    """Score candidate pairs with directed Jaccard coefficient."""
    left_mode, right_mode = _resolve_mode(mode)
    scores: dict[tuple[int, int], float] = {}

    for u, v in pairs:
        nu = _neighbor_set(train_graph, u, left_mode)
        nv = _neighbor_set(train_graph, v, right_mode)
        union = nu | nv
        if not union:
            scores[(u, v)] = 0.0
            continue
        scores[(u, v)] = len(nu & nv) / len(union)

    return scores


def score_adamic_adar(
    train_graph: nx.DiGraph,
    pairs: Sequence[tuple[int, int]],
    mode: str = "out_in",
) -> dict[tuple[int, int], float]:
    """Score candidate pairs with directed Adamic/Adar."""
    left_mode, right_mode = _resolve_mode(mode)

    # Degree map for intermediate nodes under undirected projection for stability.
    undirected = train_graph.to_undirected()
    degree_map = dict(undirected.degree())

    scores: dict[tuple[int, int], float] = {}
    for u, v in pairs:
        nu = _neighbor_set(train_graph, u, left_mode)
        nv = _neighbor_set(train_graph, v, right_mode)
        common = nu & nv

        total = 0.0
        for w in common:
            dw = degree_map.get(w, 0)
            if dw > 1:
                total += 1.0 / math.log(dw)
        scores[(u, v)] = total

    return scores


def score_personalized_pagerank(
    train_graph: nx.DiGraph,
    pairs: Sequence[tuple[int, int]],
    alpha: float = 0.85,
    max_iter: int = 100,
    tol: float = 1e-6,
) -> dict[tuple[int, int], float]:
    """Score (u, v) by Personalized PageRank probability of v seeded at u."""
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")

    nodes = list(train_graph.nodes())
    if not nodes:
        return {}

    node_to_idx = {node: idx for idx, node in enumerate(nodes)}
    n = len(nodes)

    outgoing: list[list[int]] = [[] for _ in range(n)]
    incoming: list[list[int]] = [[] for _ in range(n)]
    for src, dst in train_graph.edges():
        src_idx = node_to_idx[src]
        dst_idx = node_to_idx[dst]
        outgoing[src_idx].append(dst_idx)
        incoming[dst_idx].append(src_idx)

    out_deg = [len(outgoing[i]) for i in range(n)]
    dangling_idxs = [i for i, d in enumerate(out_deg) if d == 0]

    def compute_ppr_for_source(source: int) -> dict[int, float]:
        source_idx = node_to_idx[source]
        p = [0.0] * n
        p[source_idx] = 1.0

        x = p.copy()
        for _ in range(max_iter):
            x_new = [(1.0 - alpha) * p_i for p_i in p]

            dangling_mass = sum(x[i] for i in dangling_idxs)
            if dangling_mass > 0.0:
                x_new[source_idx] += alpha * dangling_mass

            for v_idx in range(n):
                total = 0.0
                for pred_idx in incoming[v_idx]:
                    total += x[pred_idx] / out_deg[pred_idx]
                x_new[v_idx] += alpha * total

            err = sum(abs(x_new[i] - x[i]) for i in range(n))
            x = x_new
            if err < tol:
                break

        return {node: x[node_to_idx[node]] for node in nodes}

    pairs_by_source: dict[int, list[int]] = defaultdict(list)
    for u, v in pairs:
        pairs_by_source[u].append(v)

    scores: dict[tuple[int, int], float] = {}
    for u, targets in pairs_by_source.items():
        ppr = compute_ppr_for_source(u)
        for v in targets:
            scores[(u, v)] = float(ppr.get(v, 0.0))

    return scores
