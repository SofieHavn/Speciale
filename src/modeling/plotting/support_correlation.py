import argparse
from collections import Counter
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy.stats import permutation_test, rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import COLOR_PALETTE
from modeling.plotting.tables import GBIF_MODEL_LABELS


def accuracy_interval_species(performance, n):
    """Pick the species closest to each of n accuracy targets spaced evenly over 0..1."""
    remaining = performance.sort_values(["species_accuracy", "class_name"])
    chosen = []
    for target in np.linspace(0, 1, n):
        if remaining.empty:
            break
        index = (remaining["species_accuracy"] - target).abs().idxmin()
        chosen.append(remaining.loc[index])
        remaining = remaining.drop(index)
    return pd.DataFrame(chosen)


def output_path_for_run(output_path, run):
    output_path = Path(output_path)
    run_name = "_".join(run.parts)
    return output_path.with_name(
        f"{output_path.stem}_{run_name}{output_path.suffix}"
    )


def correlation_statistics(performance):
    accuracy = performance["species_accuracy"]
    support = performance["support"]
    if len(performance) < 2 or accuracy.nunique() < 2 or support.nunique() < 2:
        return None, None

    accuracy_ranks = rankdata(accuracy)
    support_ranks = rankdata(support)
    accuracy_ranks -= accuracy_ranks.mean()
    support_ranks -= support_ranks.mean()
    scale = np.linalg.norm(accuracy_ranks) * np.linalg.norm(support_ranks)

    def statistic(permuted_accuracy, axis=-1):
        return np.sum(permuted_accuracy * support_ranks, axis=axis) / scale

    result = permutation_test(
        (accuracy_ranks,),
        statistic,
        permutation_type="pairings",
        vectorized=True,
        n_resamples=9999,
        batch=256,
        alternative="two-sided",
        random_state=0,
    )
    return result.statistic, result.pvalue


def plot_support_correlation(
    run_data, output_path, domain, label_species=None, label_accuracy_n=None,
    support_label="Evaluation species support",
):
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

    selected_runs = []
    for label, performance in run_data:
        if label_accuracy_n is not None:
            selected = accuracy_interval_species(performance, label_accuracy_n)
            if label_species is not None:
                extra = performance.loc[performance["class_name"].isin(label_species)]
                selected = pd.concat([selected, extra]).drop_duplicates("class_name")
        elif label_species is None:
            ordered = performance.sort_values(["support", "class_name"])
            selected = ordered.iloc[[0, -1]].drop_duplicates("class_name")
        else:
            selected = performance.loc[performance["class_name"].isin(label_species)]
            missing = sorted(set(label_species) - set(selected["class_name"]))
            if missing:
                print(f"{label}: species not found with positive support: {', '.join(missing)}")
        selected_runs.append(selected)

    highlighted_species = sorted({
        species for selected in selected_runs for species in selected["class_name"]
    })
    species_cmap = plt.get_cmap("tab20")
    species_colors = {
        species: species_cmap(index % 20)
        for index, species in enumerate(highlighted_species)
    }

    fig, ax = plt.subplots(figsize=(12, 7))
    for (label, performance), color in zip(run_data, colors):
        rho, p_value = correlation_statistics(performance)
        if rho is None:
            correlation = "undefined"
            significance = "undefined"
        else:
            correlation = f"{rho:.2f}"
            significance = f"{p_value:.3g}"
        print(
            f"{label}: Spearman rho = {correlation}, p = {significance} "
            f"(two-sided permutation test, n = {len(performance)} species)"
        )
        ax.scatter(
            performance["species_accuracy"],
            performance["support"],
            label=rf"{label} ($\rho$ = {correlation}, $p$ = {significance}, $n$ = {len(performance)})",
            color=color,
            alpha=0.65,
            s=24,
        )

    for (_, performance), selected, color in zip(run_data, selected_runs, colors):
        if not selected.empty:
            ax.scatter(
                selected["species_accuracy"],
                selected["support"],
                c=[species_colors[species] for species in selected["class_name"]],
                edgecolors="black",
                linewidths=1.2,
                s=64,
                zorder=3,
            )
    ax.set(
        xlabel="Species accuracy",
        ylabel=support_label,
        title="Species accuracy and support",
        xlim=(-0.02, 1.02),
    )
    ax.grid(True, alpha=0.3)
    model_handles, model_labels = ax.get_legend_handles_labels()
    species_handles = [
        Line2D(
            [0], [0], marker="o", linestyle="None", markersize=7,
            markerfacecolor=species_colors[species], markeredgecolor="black",
            label=species,
        )
        for species in highlighted_species
    ]
    ax.legend(
        model_handles + species_handles,
        model_labels + highlighted_species,
        title="Models and highlighted species",
        loc="upper left",
        bbox_to_anchor=(1.02, 1),
    )
    fig.tight_layout(rect=(0, 0, 0.76, 1))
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
        "--train_csv",
        type=Path,
        default=None,
        help="GBIF training manifest; use its species counts instead of evaluation support.",
    )
    parser.add_argument(
        "--label-species",
        nargs="+",
        default=None,
        help="Species to highlight; defaults to the lowest and highest support per model.",
    )
    parser.add_argument(
        "--label-species-file",
        type=Path,
        default=None,
        help="Text file with one species name per line to highlight; combined with --label-species.",
    )
    parser.add_argument(
        "--label-accuracy-n",
        type=int,
        default=None,
        help="Highlight N species per model closest to accuracy 0, 1/(N-1), ..., 1.",
    )
    parser.add_argument(
        "--runs",
        nargs="+",
        required=True,
        help="Run directories relative to results_dir, including CA prediction mode if present.",
    )
    args = parser.parse_args()
    if args.label_accuracy_n is not None and args.label_accuracy_n < 2:
        parser.error("--label-accuracy-n must be at least 2")

    if args.label_species_file is not None:
        file_species = [
            line.strip()
            for line in args.label_species_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if not file_species:
            parser.error(f"No species in {args.label_species_file}")
        args.label_species = list(dict.fromkeys([*(args.label_species or []), *file_species]))

    runs = [Path(run) for run in args.runs]
    if len(set(runs)) != len(runs):
        parser.error("Each run must be specified only once")

    training_support = None
    if args.train_csv is not None:
        from modeling.plotting.plotting import ModelPlotter

        manifest = pd.read_csv(args.train_csv)
        if "species" not in manifest.columns:
            raise ValueError(f"{args.train_csv} is missing the species column")
        if manifest.empty or manifest["species"].isna().any() or (
            manifest["species"].astype(str).str.strip() == ""
        ).any():
            raise ValueError(f"Missing training species in {args.train_csv}")
        training_support = ModelPlotter.training_support_from_manifest(manifest)

    model_counts = Counter(run.parts[0] for run in runs if run.parts)
    model_labels = dict(GBIF_MODEL_LABELS)
    run_data = []
    for run in runs:
        if run.is_absolute() or ".." in run.parts or len(run.parts) < 2:
            parser.error(f"Run must be a relative model/run directory: {run}")
        performance_path = args.results_dir / run / f"{args.dataset_key}_species_performance.csv"
        performance = pd.read_csv(performance_path)
        required_columns = {"species_accuracy", "support", "class_name"}
        missing_columns = required_columns - set(performance.columns)
        if missing_columns:
            raise ValueError(f"{performance_path} is missing columns: {sorted(missing_columns)}")
        numeric_columns = ["species_accuracy", "support"]
        for column in numeric_columns:
            performance[column] = pd.to_numeric(performance[column], errors="raise")
        if (
            not np.isfinite(performance[numeric_columns].to_numpy()).all()
            or not performance["species_accuracy"].between(0, 1).all()
            or (performance["support"] < 0).any()
        ):
            raise ValueError(f"Invalid species accuracy or support in {performance_path}")
        performance = performance.loc[performance["support"] > 0]
        if performance["class_name"].isna().any() or (
            performance["class_name"].astype(str).str.strip() == ""
        ).any():
            raise ValueError(f"Missing species names in {performance_path}")
        unknown = performance["class_name"].astype(str).str.strip().str.casefold() == "<unk>"
        if unknown.any():
            print(f"{run}: excluding pooled <UNK> class from species correlation")
            performance = performance.loc[~unknown]
        if performance.empty:
            raise ValueError(f"No named species with positive support in {performance_path}")
        if training_support is not None:
            performance = performance.copy()
            performance["support"] = performance["class_name"].map(training_support).fillna(0)
            missing = sorted(performance.loc[performance["support"] == 0, "class_name"])
            if missing:
                print(f"{run}: no GBIF training images for: {', '.join(missing)}")
        label = model_labels.get(run.parts[0], str(run))
        if run.parts[0] in model_labels and model_counts[run.parts[0]] > 1:
            label = f"{label} ({'/'.join(run.parts[1:])})"
        run_data.append((label, performance))

    if args.label_species is not None:
        available = set().union(*(set(data["class_name"]) for _, data in run_data))
        missing = sorted(set(args.label_species) - available)
        if missing:
            raise ValueError(f"Species not found in any run: {', '.join(missing)}")
        print(
            f"Highlighting {len(args.label_species)} selected species: "
            f"{', '.join(args.label_species)}"
        )
    for run, model_data in zip(runs, run_data):
        output_path = output_path_for_run(args.output, run)
        saved_path = plot_support_correlation(
            [model_data], output_path, args.domain, label_species=args.label_species,
            label_accuracy_n=args.label_accuracy_n,
            support_label=(
                "GBIF training images per species"
                if training_support is not None else "Evaluation species support"
            ),
        )
        print(f"Saved {saved_path}")


if __name__ == "__main__":
    main()
