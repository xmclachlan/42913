from __future__ import annotations

import argparse
from pathlib import Path

from src.pipeline import run_multi_seed_experiments
from src.utils import save_results_csv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run GraphRAG link prediction experiments")
    parser.add_argument("--data-path", type=Path, default=Path("data/raw/wiki-Vote.txt"))
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--neg-ratio", type=int, default=10)
    parser.add_argument("--k-values", type=int, nargs="+", default=[10])
    parser.add_argument("--k-min", type=int, default=None)
    parser.add_argument("--k-max", type=int, default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument(
        "--algorithms",
        type=str,
        nargs="+",
        default=["common_neighbors", "jaccard", "adamic_adar", "personalized_pagerank"],
    )
    parser.add_argument("--output-csv", type=Path, default=Path("results/metrics.csv"))
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint for running single or multi-seed experiments."""
    args = parse_args()

    if not args.data_path.exists():
        raise FileNotFoundError(
            f"Data file not found at {args.data_path}. Download wiki-Vote.txt and place it there."
        )

    k_values = args.k_values
    if args.k_min is not None or args.k_max is not None:
        if args.k_min is None or args.k_max is None:
            raise ValueError("Both --k-min and --k-max must be set when using K ranges")
        if args.k_min <= 0 or args.k_max <= 0:
            raise ValueError("K range must be positive")
        if args.k_min > args.k_max:
            raise ValueError("--k-min must be <= --k-max")
        k_values = list(range(args.k_min, args.k_max + 1))

    results = run_multi_seed_experiments(
        data_path=args.data_path,
        train_ratio=args.train_ratio,
        neg_ratio=args.neg_ratio,
        k_values=k_values,
        seeds=args.seeds,
        algorithms=args.algorithms,
    )

    df = save_results_csv(results, args.output_csv)
    print(df)
    print(f"Saved metrics to: {args.output_csv}")


if __name__ == "__main__":
    main()
