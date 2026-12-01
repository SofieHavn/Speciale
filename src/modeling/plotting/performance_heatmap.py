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


MODEL_NAMES = {
    "vanilla_single": "Vanilla single",
    "vanilla_single_small": "Vanilla single*",
    "simple_hierarchical": "Simple hierarchical",
}


def model_display_name(run):
    if run.parts[0] in MODEL_NAMES:
        return MODEL_NAMES[run.parts[0]]
    if run.parts[0] == "consistency_aware":
        criterion = "wAF1" if "macrof1" in "/".join(run.parts) else "loss"
        return f"Consistency-aware ({criterion})"
    return "/".join(run.parts)


def dataset_display_name(dataset_key):
    parts = dataset_key.split("_")
    return " ".join([parts[0].upper() if len(parts[0]) <= 4 else parts[0].capitalize(), *parts[1:]])


def _species_performance_path(results_dir, run, dataset_key):
    filename = f"{dataset_key}_species_performance.csv"
    path = results_dir / run / filename
    if (
        path.is_file()
        or run.parts[0] not in {"consistency_aware", "consistency-aware"}
        or run.parts[-1] in {"raw", "ensemble"}
    ):
        return path
    raw_path = results_dir / run / "raw" / filename
    return raw_path if raw_path.is_file() else path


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
            "Run directories relative to results_dir, e.g. vanilla_single/100_epochs "
            "or consistency_aware/ca_a0.25_b0.75/raw. If the prediction mode is "
            "omitted for a consistency-aware run, raw results are used when present."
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
    parser.add_argument(
        "--no-support",
        "--no_support",
        action="store_true",
        help="Hide training-support counts in species labels.",
    )
    parser.add_argument(
        "--model_labels", nargs="+", default=None,
        help="Display names for the runs, in order; defaults to names derived from the run path.",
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
    if args.model_labels is not None and len(args.model_labels) != len(runs):
        parser.error("--model_labels must have one name per run")
    if len(set(runs)) != len(runs):
        parser.error("Each run must be specified only once")
    performance_paths = []
    for run in runs:
        if run.is_absolute() or ".." in run.parts or len(run.parts) < 2:
            parser.error(f"Run must be a relative model/run directory: {run}")
        performance_path = _species_performance_path(
            args.results_dir, run, args.dataset_key
        )
        if not performance_path.is_file():
            raise FileNotFoundError(f"Missing species performance: {performance_path}")
        performance_paths.append(performance_path)

    output_dir = (
        args.output_dir
        or args.results_dir / "plots" / args.domain / "performance_heatmaps"
    )
    species = read_species_file(args.species_file) if args.species_file else None
    training_support = None
    if args.train_csv is not None and not args.no_support:
        manifest = pd.read_csv(args.train_csv)
        training_support = ModelPlotter.training_support_from_manifest(manifest)
    selection_name = (
        f"selected_{args.species_file.stem}" if species is not None else f"top{args.top_n}"
    )

    plotter = ModelPlotter(output_dir, domain=args.domain)
    for index, (run, performance_path) in enumerate(zip(runs, performance_paths)):
        performance = pd.read_csv(performance_path)
        run_species = species
        if species is not None:
            supported_species = set(
                performance.loc[performance["support"] > 0, "class_name"]
            )
            missing_species = [
                name for name in species if name not in supported_species
            ]
            if missing_species:
                print(
                    f"{run}: selected species without positive support, omitting: "
                    f"{', '.join(missing_species)}"
                )
            run_species = [
                name for name in species if name in supported_species
            ]
            if not run_species:
                print(
                    f"Skipped {run}: none of the selected species have positive support."
                )
                continue
        path = plotter.plot_hierarchical_performance_heatmap(
            performance,
            top_n=args.top_n,
            filename=(
                f"{'_'.join(run.parts)}_{args.dataset_key}_"
                f"performance_heatmap_{selection_name}.png"
            ),
            species=run_species,
            training_support=training_support,
            include_overall=not args.no_overall,
            title=(
                f"Hierarchical performance on {dataset_display_name(args.dataset_key)}: "
                f"{args.model_labels[index] if args.model_labels else model_display_name(run)}"
            ),
        )
        print(f"Saved {path}" if path else f"Skipped {run}: no species with positive support.")


if __name__ == "__main__":
    main()
