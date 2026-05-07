import networkx as nx

from src.split import random_edge_split


def test_random_edge_split_sizes() -> None:
    g = nx.DiGraph()
    g.add_edges_from([(1, 2), (2, 3), (3, 4), (4, 5), (5, 1)])

    split = random_edge_split(g, train_ratio=0.8, seed=1)
    assert len(split.train_edges) + len(split.test_pos_edges) == 5
    assert len(split.train_edges) >= 1
    assert len(split.test_pos_edges) >= 1
