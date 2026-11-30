import argparse
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from modeling.plotting.plotting import ModelPlotter


def read_species_file(path):
    species = [
        line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    if not species:
        raise ValueError(f"No species in {path}")
    return species


def main():
    parser = argparse.ArgumentParser(
        description="Plot the hierarchical performance heatmap for each model run."
    )
    parser.add_argument(
        "--results_dir", type=Path, required=True,
        help="Root analysis_results directory containing model/run folders.",
    )
    parser.add_argument(
        "--output_dir", type=Path, default=None,
        help="Output folder; defaults to results_dir/plots/<domain>/performance_heatmaps.",
    )
    parser.add_argument(
        "--runs", nargs="+", required=True,
        help=(
            "Run directories relative to results_dir, including the prediction mode "
            "for consistency-aware runs, e.g. vanilla_single/100_epochs "
            "or consistency_aware/ca_a0.25_b0.75/raw."
        ),
    )
    parser.add_argument("--domain", choices=["plants", "insects"], default="insects")
    parser.add_argument("--dataset_key", default="gbif_test")
    parser.add_argument(
        "--train_csv", type=Path, default=None,
        help="Training manifest with a species column; adds (n=x) training support to labels.",
    )
    parser.add_argument(
        "--no_overall", action="store_true",
        help="Omit the aggregated 'All species' row.",
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--species_file", type=Path, default=None,
        help="Text file with one species per line; rows follow the file order.",
    )
    selection.add_argument(
        "--top_n", type=int, default=30,
        help="Plot the N species with the lowest species accuracy (default: 30).",
    )
    args = parser.parse_args()

    runs = [Path(run) for run in args.runs]
    if len(set(runs)) != len(runs):
        parser.error("Each run must be specified only once")
    for run in runs:
        if run.is_absolute() or ".." in run.parts or len(run.parts) < 2:
            parser.error(f"Run must be a relative model/run directory: {run}")
        performance_path = (
            args.results_dir / run / f"{args.dataset_key}_species_performance.csv"
        )
        if not performance_path.is_file():
            raise FileNotFoundError(f"Missing species performance: {performance_path}")

    output_dir = (
        args.output_dir
        or args.results_dir / "plots" / args.domain / "performance_heatmaps"
    )
    species = read_species_file(args.species_file) if args.species_file else None
    training_support = (
        ModelPlotter.training_support_from_manifest(pd.read_csv(args.train_csv))
        if args.train_csv is not None
        else None
    )
    selection_name = (
        f"selected_{args.species_file.stem}" if species is not None else f"top{args.top_n}"
    )

    plotter = ModelPlotter(output_dir, domain=args.domain)
    for run in runs:
        performance = pd.read_csv(
            args.results_dir / run / f"{args.dataset_key}_species_performance.csv"
        )
        path = plotter.plot_hierarchical_performance_heatmap(
            performance,
            top_n=args.top_n,
            filename=(
                f"{'_'.join(run.parts)}_{args.dataset_key}_"
                f"performance_heatmap_{selection_name}.png"
            ),
            species=species,
            training_support=training_support,
            include_overall=not args.no_overall,
        )
        print(f"Saved {path}" if path else f"Skipped {run}: no species with positive support.")


if __name__ == "__main__":
    main()
