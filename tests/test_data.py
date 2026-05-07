from src.data import build_digraph


def test_build_digraph_adds_edges() -> None:
    g = build_digraph([(1, 2), (2, 3)])
    assert g.has_edge(1, 2)
    assert g.has_edge(2, 3)
