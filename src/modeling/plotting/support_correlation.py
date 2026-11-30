import argparse
from collections import Counter
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import COLOR_PALETTE
from modeling.plotting.tables import GBIF_MODEL_LABELS


def plot_support_correlation(run_data, output_path, domain):
    palette = COLOR_PALETTE[domain]
    colors = [
        palette["mid"],
        palette["complementary"],
        COLOR_PALETTE["teal"]["dark"],
        COLOR_PALETTE["pink"]["mid"],
        COLOR_PALETTE["brown"]["mid"],
        COLOR_PALETTE["blue"]["mid"],
    ]
    for group in COLOR_PALETTE.values():
        for color in group.values():
            if color not in colors:
                colors.append(color)
    if len(run_data) > len(colors):
        raise ValueError(f"At most {len(colors)} model runs can be plotted with distinct colors")

    fig, ax = plt.subplots(figsize=(10, 7))
    for (label, performance), color in zip(run_data, colors):
        ax.scatter(
            performance["species_accuracy"],
            performance["support"],
            label=label,
            color=color,
            alpha=0.65,
            s=24,
        )
    ax.set(
        xlabel="Species accuracy",
        ylabel="Species support",
        title="Species accuracy and support",
        xlim=(-0.02, 1.02),
    )
    ax.grid(True, alpha=0.3)
    ax.legend(title="Model")
    fig.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def main():
    parser = argparse.ArgumentParser(
        description="Compare species accuracy against support for model runs."
    )
    parser.add_argument("--results_dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--domain", choices=["plants", "insects"], required=True)
    parser.add_argument("--dataset_key", default="val")
    parser.add_argument(
        "--runs",
        nargs="+",
        required=True,
        help="Run directories relative to results_dir, including CA prediction mode if present.",
    )
    args = parser.parse_args()

    runs = [Path(run) for run in args.runs]
    if len(set(runs)) != len(runs):
        parser.error("Each run must be specified only once")

    model_counts = Counter(run.parts[0] for run in runs if run.parts)
    model_labels = dict(GBIF_MODEL_LABELS)
    run_data = []
    for run in runs:
        if run.is_absolute() or ".." in run.parts or len(run.parts) < 2:
            parser.error(f"Run must be a relative model/run directory: {run}")
        performance_path = args.results_dir / run / f"{args.dataset_key}_species_performance.csv"
        performance = pd.read_csv(performance_path)
        required_columns = {"species_accuracy", "support"}
        missing_columns = required_columns - set(performance.columns)
        if missing_columns:
            raise ValueError(f"{performance_path} is missing columns: {sorted(missing_columns)}")
        for column in required_columns:
            performance[column] = pd.to_numeric(performance[column], errors="raise")
        if (
            not np.isfinite(performance[list(required_columns)].to_numpy()).all()
            or not performance["species_accuracy"].between(0, 1).all()
            or (performance["support"] < 0).any()
        ):
            raise ValueError(f"Invalid species accuracy or support in {performance_path}")
        performance = performance.loc[performance["support"] > 0]
        if performance.empty:
            raise ValueError(f"No species with positive support in {performance_path}")
        label = model_labels.get(run.parts[0], str(run))
        if run.parts[0] in model_labels and model_counts[run.parts[0]] > 1:
            label = f"{label} ({'/'.join(run.parts[1:])})"
        run_data.append((label, performance))

    output_path = plot_support_correlation(run_data, args.output, args.domain)
    print(f"Saved {output_path}")


if __name__ == "__main__":
    main()
