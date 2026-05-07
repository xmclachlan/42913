import networkx as nx

from src.scores import score_common_neighbors, score_jaccard


def test_common_neighbors_non_negative() -> None:
    g = nx.DiGraph()
    g.add_edges_from([(1, 3), (2, 3), (1, 4), (4, 2)])
    scores = score_common_neighbors(g, [(1, 2)])
    assert scores[(1, 2)] >= 0.0


def test_jaccard_in_range() -> None:
    g = nx.DiGraph()
    g.add_edges_from([(1, 3), (2, 3), (1, 4), (4, 2)])
    scores = score_jaccard(g, [(1, 2)])
    assert 0.0 <= scores[(1, 2)] <= 1.0
