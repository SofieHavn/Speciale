import argparse
from pathlib import Path
import sys

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[2]))

from modeling.plotting.plotting import ModelPlotter
from modeling.plotting.tables import generate_latex_tables


def build_single_species_confusion(hardest_species, mistakes, species_name):
    selected = hardest_species.loc[hardest_species["class_name"] == species_name]
    if selected.empty:
        raise ValueError(f"Species is not present in hardest-class data: {species_name}")

    class_id = int(selected.iloc[0]["class_id"])
    support = int(selected.iloc[0]["support"])
    class_mistakes = mistakes[mistakes["true_class_id"] == class_id]
    incorrect_predictions = class_mistakes["predicted_class_id"].value_counts()

    if incorrect_predictions.empty:
        predicted_label = "No incorrect predictions"
        predicted_count = 0
    else:
        predicted_id = int(incorrect_predictions.index[0])
        predicted_count = int(incorrect_predictions.iloc[0])
        predicted_rows = mistakes.loc[
            mistakes["predicted_class_id"] == predicted_id,
            "predicted_species",
        ].dropna()
        predicted_label = (
            predicted_rows.iloc[0] if not predicted_rows.empty else str(predicted_id)
        )

    correct_count = support - len(class_mistakes)
    return pd.DataFrame(
        [[correct_count, predicted_count]],
        index=[species_name],
        columns=[f"Correct: {species_name}", f"Predicted as: {predicted_label}"],
    )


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
    args = parser.parse_args()

    results_dir = args.results_dir
    output_dir = args.output_dir or results_dir
    required_files = [
        "loss_history.csv",
        "species_hard_classes.csv",
        "species_misclassifications.csv",
        "species_correct_examples.csv",
    ]
    missing_files = [name for name in required_files if not (results_dir / name).is_file()]
    if missing_files:
        missing_list = ", ".join(missing_files)
        raise FileNotFoundError(
            f"Missing plot input CSV(s) in {results_dir}: {missing_list}. "
            "Run the model analysis first to create these artifacts."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    plotter = ModelPlotter(output_dir, domain=args.domain)

    loss_history = pd.read_csv(results_dir / "loss_history.csv")
    mistakes = pd.read_csv(results_dir / "species_misclassifications.csv")
    correct_examples = pd.read_csv(results_dir / "species_correct_examples.csv")
    hardest_species = pd.read_csv(results_dir / "species_hard_classes.csv")
    confusion = build_single_species_confusion(
        hardest_species,
        mistakes,
        args.confusion_species,
    )
    confusion.to_csv(output_dir / "species_confusion_single.csv")

    plots = [
        plotter.plot_loss_history(loss_history),
        plotter.plot_single_species_confusion(
            confusion,
            args.confusion_species,
        ),
    ]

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
        )
    )

    for plot_path in plots:
        if plot_path is not None:
            print(f"Saved {plot_path}")
        else:
            print("Skipped a plot because its input data was empty.")

    for table_path in generate_latex_tables(results_dir, output_dir):
        print(f"Saved {table_path}")


if __name__ == "__main__":
    main()