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
        description="Plot the hierarchical performance heatmap for one model run."
    )
    parser.add_argument(
        "--results_dir", type=Path, required=True,
        help="Analysis results directory for one model run and prediction mode.",
    )
    parser.add_argument("--output_dir", type=Path, required=True)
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
    parser.add_argument(
        "--filename", default=None,
        help="Output filename; defaults to a name describing the selection.",
    )
    args = parser.parse_args()

    performance = pd.read_csv(
        args.results_dir / f"{args.dataset_key}_species_performance.csv"
    )
    species = read_species_file(args.species_file) if args.species_file else None
    training_support = (
        ModelPlotter.training_support_from_manifest(pd.read_csv(args.train_csv))
        if args.train_csv is not None
        else None
    )
    if args.filename is not None:
        filename = args.filename
    else:
        selection_name = (
            f"selected_{args.species_file.stem}" if species is not None else f"top{args.top_n}"
        )
        filename = (
            f"{args.dataset_key}_species_hierarchical_performance_heatmap_{selection_name}.png"
        )

    path = ModelPlotter(args.output_dir, domain=args.domain).plot_hierarchical_performance_heatmap(
        performance,
        top_n=args.top_n,
        filename=filename,
        species=species,
        training_support=training_support,
        include_overall=not args.no_overall,
    )
    print(f"Saved {path}" if path else "Skipped: no species with positive support.")


if __name__ == "__main__":
    main()
