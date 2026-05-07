from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd

from src.eval import EvalResult


def set_global_seed(seed: int) -> None:
    """Seed Python and NumPy RNGs for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)


def group_test_edges_by_source(
    edges: list[tuple[int, int]],
) -> dict[int, set[int]]:
    """Convert edge list to {source: {targets}} mapping."""
    out: dict[int, set[int]] = {}
    for u, v in edges:
        out.setdefault(u, set()).add(v)
    return out


def save_results_csv(results: list[EvalResult], output_path: str | Path) -> pd.DataFrame:
    """Persist evaluation results to CSV and return DataFrame."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    rows = [
        {
            "algorithm": r.algorithm,
            "k": r.k,
            "macro_precision_at_k": r.macro_precision_at_k,
            "micro_precision_at_k": r.micro_precision_at_k,
            "num_sources": r.num_sources,
            "num_test_pos_edges": r.num_test_pos_edges,
        }
        for r in results
    ]

    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    return df
