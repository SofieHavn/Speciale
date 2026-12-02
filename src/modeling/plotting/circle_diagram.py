import argparse
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from modeling.plotting.plotting import ModelPlotter
from modeling.runners.plot_results_runner import (
    build_single_species_prediction_counts,
    dataset_label_for_key,
    species_example_images,
)


def main():
    parser = argparse.ArgumentParser(
        description="Plot prediction distributions for selected species."
    )
    parser.add_argument(
        "--results_dir", type=Path, required=True,
        help="Analysis results directory for one model run and prediction mode.",
    )
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--domain", choices=["plants", "insects"], default="insects")
    parser.add_argument("--dataset_key", default="gbif_test")
    parser.add_argument(
        "--species", nargs="+", default=["Bombus terrestris", "Bombus hortorum"],
        help="Species names, each quoted if it contains spaces.",
    )
    args = parser.parse_args()

    performance = pd.read_csv(
        args.results_dir / f"{args.dataset_key}_species_performance.csv"
    )
    mistakes = pd.read_csv(
        args.results_dir / f"{args.dataset_key}_species_misclassifications.csv"
    )
    correct = pd.read_csv(
        args.results_dir / f"{args.dataset_key}_species_correct_examples.csv"
    )

    for species in args.species:
        row = performance.loc[performance["class_name"] == species]
        if row.empty or row.iloc[0]["support"] <= 0:
            raise ValueError(f"No samples found for {species}")

    plotter = ModelPlotter(args.output_dir, domain=args.domain)
    for species in args.species:
        row = performance.loc[performance["class_name"] == species]
        class_id = int(row.iloc[0]["class_id"])
        path = plotter.plot_species_prediction_donut(
            build_single_species_prediction_counts(performance, mistakes, species),
            species,
            filename=(
                f"{args.dataset_key}_species_prediction_distribution_"
                f"{species.lower().replace(' ', '_')}.png"
            ),
            example_images=species_example_images(correct, mistakes, class_id),
            dataset_label=dataset_label_for_key(args.dataset_key),
        )
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
