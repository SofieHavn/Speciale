import argparse
from pathlib import Path
import sys

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[2]))

from modeling.plotting.plotting import ModelPlotter
from modeling.plotting.tables import generate_latex_tables


def build_single_species_prediction_counts(
    hardest_species,
    mistakes,
    species_name,
    top_n=8,
):
    selected = hardest_species.loc[hardest_species["class_name"] == species_name]
    if selected.empty:
        raise ValueError(f"Species is not present in hardest-class data: {species_name}")

    class_id = int(selected.iloc[0]["class_id"])
    support = int(selected.iloc[0]["support"])
    class_mistakes = mistakes[mistakes["true_class_id"] == class_id]
    correct_count = support - len(class_mistakes)
    counts = [{"predicted_species": f"Correct: {species_name}", "count": correct_count}]

    if not class_mistakes.empty:
        predicted_counts = (
            class_mistakes.groupby(["predicted_class_id", "predicted_species"], dropna=False)
            .size()
            .rename("count")
            .reset_index()
            .sort_values("count", ascending=False)
        )
        for _, prediction in predicted_counts.head(top_n).iterrows():
            label = prediction["predicted_species"]
            if pd.isna(label):
                label = f"Class {int(prediction['predicted_class_id'])}"
            counts.append({"predicted_species": str(label), "count": int(prediction["count"])})

        other_errors = int(predicted_counts.iloc[top_n:]["count"].sum())
        if other_errors:
            counts.append({"predicted_species": "Other errors", "count": other_errors})

    return pd.DataFrame(counts)


def main():
    parser = argparse.ArgumentParser(
        description="Create model plots from saved analysis CSV files."
    )
    parser.add_argument(
        "--results_dir",
        type=Path,
        required=True,
        help="Directory containing the saved history and analysis CSV files.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=None,
        help="Directory for plots. Defaults to results_dir.",
    )
    parser.add_argument(
        "--domain",
        choices=["plants", "insects"],
        default="insects",
        help="Select the matching configured plot palette.",
    )
    parser.add_argument(
        "--confusion_species",
        default="Xylocopa iris",
        help="True species to focus on in the confusion plot.",
    )

    parser.add_argument(
        "--dataset_key",
        default="val",
        help="Dataset key used in analysis filenames, such as val or test.",
    )
    parser.add_argument(
        "--gbif_reference_csv",
        type=Path,
        default=None,
        help="Optional GBIF manifest CSV containing image_path and species columns.",
    )

    args = parser.parse_args()

    results_dir = args.results_dir
    output_dir = args.output_dir or results_dir
    is_validation_dataset = args.dataset_key.lower().startswith("val")
    required_files = [
        f"{args.dataset_key}_species_hard_classes.csv",
        f"{args.dataset_key}_species_performance.csv",
        f"{args.dataset_key}_species_misclassifications.csv",
        f"{args.dataset_key}_species_correct_examples.csv",
    ]
    if is_validation_dataset:
        required_files.append("loss_history.csv")
    missing_files = [name for name in required_files if not (results_dir / name).is_file()]
    if missing_files:
        missing_list = ", ".join(missing_files)
        raise FileNotFoundError(
            f"Missing plot input CSV(s) in {results_dir}: {missing_list}. "
            "Run the model analysis first to create these artifacts."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    plotter = ModelPlotter(output_dir, domain=args.domain)

    loss_history = (
        pd.read_csv(results_dir / "loss_history.csv")
        if is_validation_dataset
        else None
    )
    mistakes = pd.read_csv(
        results_dir / f"{args.dataset_key}_species_misclassifications.csv"
    )
    gbif_reference = None
    if args.gbif_reference_csv is not None:
        if not args.gbif_reference_csv.is_file():
            raise FileNotFoundError(
                f"GBIF reference manifest does not exist: {args.gbif_reference_csv}"
            )
        gbif_reference = pd.read_csv(args.gbif_reference_csv)
    correct_examples = pd.read_csv(
        results_dir / f"{args.dataset_key}_species_correct_examples.csv"
    )
    hardest_species = pd.read_csv(
        results_dir / f"{args.dataset_key}_species_hard_classes.csv"
    )
    species_performance = pd.read_csv(
        results_dir / f"{args.dataset_key}_species_performance.csv"
    )
    hardest_names = hardest_species["class_name"].tolist()
    species_to_plot = (
        [args.confusion_species]
        if args.confusion_species in hardest_names
        else []
    )
    species_to_plot.extend(
        name for name in hardest_names if name not in species_to_plot
    )
    species_to_plot = species_to_plot[:5]

    plots = []
    if loss_history is not None:
        plots.append(
            plotter.plot_loss_history(
                loss_history,
                filename=f"{args.dataset_key}_loss_curve.png",
            )
        )
    plots.append(
        plotter.plot_hierarchical_performance_heatmap(
            species_performance,
            filename=(
                f"{args.dataset_key}_species_hierarchical_performance_heatmap.png"
            ),
        )
    )
    for species_name in species_to_plot:
        prediction_counts = build_single_species_prediction_counts(
            hardest_species,
            mistakes,
            species_name,
        )
        file_slug = species_name.lower().replace(" ", "_")
        prediction_counts.to_csv(
            output_dir
            / f"{args.dataset_key}_species_prediction_counts_{file_slug}.csv",
            index=False,
        )
        plots.append(
            plotter.plot_species_prediction_donut(
                prediction_counts,
                species_name,
                filename=(
                    f"{args.dataset_key}_species_prediction_distribution_"
                    f"{file_slug}.png"
                ),
            )
        )

    id_to_name = {}
    if {"true_class_id", "true_species"}.issubset(correct_examples.columns):
        id_to_name.update(
            correct_examples.drop_duplicates("true_class_id")
            .set_index("true_class_id")["true_species"]
            .to_dict()
        )
    if {"predicted_class_id", "predicted_species"}.issubset(mistakes.columns):
        id_to_name.update(
            mistakes.drop_duplicates("predicted_class_id")
            .set_index("predicted_class_id")["predicted_species"]
            .to_dict()
        )

    plots.append(
        plotter.plot_species_misclassification_examples(
            mistakes,
            correct_examples,
            id_to_name,
            hardest_class_ids=hardest_species["class_id"].tolist(),
            filename=f"{args.dataset_key}_species_misclassification_examples.png",
            gbif_reference=gbif_reference,
        )
    )
    if args.gbif_reference_csv is not None:
        plots.append(
            plotter.plot_cross_dataset_species_examples(
                mistakes,
                gbif_reference,
                filename=f"{args.dataset_key}_species_gbif_comparison.png",
            )
        )

    for plot_path in plots:
        if plot_path is not None:
            print(f"Saved {plot_path}")
        else:
            print("Skipped a plot because its input data was empty.")

    for table_path in generate_latex_tables(
        results_dir,
        output_dir,
        dataset_key=args.dataset_key,
    ):
        print(f"Saved {table_path}")


if __name__ == "__main__":
    main()