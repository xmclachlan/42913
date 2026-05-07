from __future__ import annotations

import random
from dataclasses import dataclass

import networkx as nx


@dataclass
class EdgeSplit:
    train_graph: nx.DiGraph
    train_edges: list[tuple[int, int]]
    test_pos_edges: list[tuple[int, int]]


def random_edge_split(
    graph: nx.DiGraph,
    train_ratio: float = 0.8,
    seed: int = 42,
    keep_all_nodes: bool = True,
) -> EdgeSplit:
    """Randomly split observed edges into train and positive test edges."""
    if not 0.0 < train_ratio < 1.0:
        raise ValueError("train_ratio must be in (0, 1)")

    edges = list(graph.edges())
    if len(edges) < 2:
        raise ValueError("graph must contain at least two edges for splitting")

    rng = random.Random(seed)
    rng.shuffle(edges)

    split_idx = int(len(edges) * train_ratio)
    split_idx = min(max(split_idx, 1), len(edges) - 1)

    train_edges = edges[:split_idx]
    test_pos_edges = edges[split_idx:]

    train_graph = nx.DiGraph()
    if keep_all_nodes:
        train_graph.add_nodes_from(graph.nodes())
    train_graph.add_edges_from(train_edges)

    return EdgeSplit(
        train_graph=train_graph,
        train_edges=train_edges,
        test_pos_edges=test_pos_edges,
    )
