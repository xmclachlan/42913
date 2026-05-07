from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.data import load_wiki_vote_graph


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate project visualizations")
    parser.add_argument("--data-path", type=Path, default=Path("data/raw/wiki-Vote.txt"))
    parser.add_argument("--metrics-csv", type=Path, default=Path("results/metrics.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/figures"))
    return parser.parse_args()


def plot_degree_distribution(data_path: Path, output_dir: Path) -> Path:
    graph = load_wiki_vote_graph(data_path)
    degrees = [d for _, d in graph.degree()]

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "degree_distribution.png"

    plt.figure(figsize=(8, 5))
    plt.hist(degrees, bins=50, edgecolor="black")
    plt.yscale("log")
    plt.title("Wikipedia Vote Network Degree Distribution")
    plt.xlabel("Node degree (in + out)")
    plt.ylabel("Frequency (log scale)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
    return out_path


def plot_precision_by_k(metrics_csv: Path, output_dir: Path) -> Path:
    df = pd.read_csv(metrics_csv)
    grouped = (
        df.groupby(["algorithm", "k"], as_index=False)["macro_precision_at_k"]
        .agg(["mean", "std"])
        .reset_index()
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "precision_at_k.png"

    plt.figure(figsize=(9, 5))
    for algorithm in sorted(grouped["algorithm"].unique()):
        subset = grouped[grouped["algorithm"] == algorithm].sort_values("k")
        plt.plot(subset["k"], subset["mean"], marker="o", label=algorithm)
        plt.fill_between(
            subset["k"],
            subset["mean"] - subset["std"].fillna(0.0),
            subset["mean"] + subset["std"].fillna(0.0),
            alpha=0.15,
        )

    plt.title("Precision@K by Algorithm (mean ± std across seeds)")
    plt.xlabel("K")
    plt.ylabel("Macro Precision@K")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
    return out_path


def main() -> None:
    args = parse_args()

    if not args.data_path.exists():
        raise FileNotFoundError(f"Data file not found: {args.data_path}")
    if not args.metrics_csv.exists():
        raise FileNotFoundError(f"Metrics CSV not found: {args.metrics_csv}")

    deg_path = plot_degree_distribution(args.data_path, args.output_dir)
    prk_path = plot_precision_by_k(args.metrics_csv, args.output_dir)

    print(f"Saved degree distribution figure to: {deg_path}")
    print(f"Saved Precision@K figure to: {prk_path}")


if __name__ == "__main__":
    main()
