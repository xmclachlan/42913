from __future__ import annotations

from pathlib import Path
from typing import Iterable

import networkx as nx


def parse_wiki_vote_file(file_path: str | Path) -> list[tuple[int, int]]:
    """Parse SNAP wiki-Vote text file into directed edge list (u, v)."""
    path = Path(file_path)
    edges: list[tuple[int, int]] = []

    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue

            parts = line.split()
            if len(parts) < 2:
                continue

            u, v = int(parts[0]), int(parts[1])
            if u == v:
                continue
            edges.append((u, v))

    return edges


def build_digraph(edges: Iterable[tuple[int, int]]) -> nx.DiGraph:
    """Build directed graph from edge list."""
    graph = nx.DiGraph()
    graph.add_edges_from(edges)
    return graph


def load_wiki_vote_graph(file_path: str | Path) -> nx.DiGraph:
    """Convenience loader: parse file and return nx.DiGraph."""
    edges = parse_wiki_vote_file(file_path)
    return build_digraph(edges)
