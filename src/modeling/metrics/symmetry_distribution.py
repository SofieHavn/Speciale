import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def symmetry_distribution(pairs):
    if "symmetry" not in pairs.columns:
        raise ValueError("Input CSV is missing the symmetry column")
    if pairs.empty:
        raise ValueError("Input CSV contains no species pairs")

    scores = pd.to_numeric(pairs["symmetry"], errors="raise").to_numpy()
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("Symmetry values must be finite numbers between 0 and 1")

    counts, _ = np.histogram(scores, bins=np.arange(11) / 10)
    labels = [f"{i * 10}-<{(i + 1) * 10}%" for i in range(9)]
    labels.append("90-100%")
    return pd.DataFrame({
        "symmetry_range": labels,
        "pairs": counts,
        "percentage": counts * 100 / len(scores),
    })


def plot_distribution(distribution, output):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(distribution["symmetry_range"], distribution["percentage"])
    ax.bar_label(bars, labels=distribution["pairs"].astype(str), padding=3)
    ax.set(
        xlabel="Pairwise symmetry",
        ylabel="Species pairs (%)",
        title=f"Distribution of pairwise symmetry (n={distribution['pairs'].sum()})",
    )
    ax.margins(y=0.15)
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Summarize pairwise symmetry scores in 10-percentage-point bins."
    )
    parser.add_argument("pairs_csv", type=Path)
    parser.add_argument("--output", type=Path, help="Optional output CSV")
    parser.add_argument("--plot", type=Path, help="Optional bar chart file")
    args = parser.parse_args()

    distribution = symmetry_distribution(pd.read_csv(args.pairs_csv))
    print(distribution.to_string(index=False, formatters={"percentage": "{:.2f}".format}))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        distribution.to_csv(args.output, index=False)
        print(f"Saved {args.output}")
    if args.plot:
        plot_distribution(distribution, args.plot)
        print(f"Saved {args.plot}")


if __name__ == "__main__":
    main()
