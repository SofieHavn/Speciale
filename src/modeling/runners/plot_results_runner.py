import argparse
from pathlib import Path
import sys

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[2]))

from modeling.plotting.plotting import (
    CORRECT_GENUS_OTHER_ERRORS,
    LOSS_MAX_EPOCHS,
    OTHER_ERRORS,
    ModelPlotter,
    maximum_visible_loss,
    prediction_matches_genus,
)
from modeling.plotting.performance_heatmap import model_display_name
from modeling.plotting.tables import (
    TEST_DATASET_LABELS,
    TEST_HISTORY_KEYS,
    create_comparison_table,
    create_gbif_model_comparison_table,
    generate_latex_tables,
)
from modeling.result_paths import add_ca_prediction_mode_argument, resolve_ca_results_dir


def find_run_directories(results_root, run_ids, disable_test_time_ensemble=None):
    results_root = Path(results_root)
    if not results_root.is_dir():
        raise FileNotFoundError(f"Results directory does not exist: {results_root}")

    run_directories = []
    missing_run_ids = []
    for run_id in dict.fromkeys(run_ids):
        if Path(run_id).name != run_id or run_id in {".", ".."}:
            raise ValueError(f"Run ID must be a directory name: {run_id}")
        matches = sorted(
            (
                model_dir.name,
                run_id,
                resolve_ca_results_dir(model_dir / run_id, disable_test_time_ensemble)
                if model_dir.name == "consistency_aware"
                else model_dir / run_id,
            )
            for model_dir in results_root.iterdir()
            if model_dir.is_dir() and (model_dir / run_id).is_dir()
        )
        if not matches:
            missing_run_ids.append(run_id)
        run_directories.extend(matches)

    if missing_run_ids:
        raise FileNotFoundError(
            f"Run ID(s) not found under {results_root}: "
            f"{', '.join(missing_run_ids)}"
        )
    return run_directories


def dataset_label_for_key(dataset_key):
    key = TEST_HISTORY_KEYS.get(dataset_key, dataset_key.removesuffix("_test"))
    return TEST_DATASET_LABELS.get(key, dataset_key.replace("_", " "))


def build_single_species_prediction_counts(
    hardest_species,
    mistakes,
    species_name,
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
            .sort_values("count", ascending=False, kind="stable")
        )
        other_counts = {CORRECT_GENUS_OTHER_ERRORS: 0, OTHER_ERRORS: 0}
        for index, (_, prediction) in enumerate(predicted_counts.iterrows()):
            label = prediction["predicted_species"]
            if pd.isna(label):
                label = f"Class {int(prediction['predicted_class_id'])}"
            label = str(label)
            count = int(prediction["count"])
            if index < 12:
                counts.append({"predicted_species": label, "count": count})
            else:
                group = (
                    CORRECT_GENUS_OTHER_ERRORS
                    if prediction_matches_genus(label, species_name)
                    else OTHER_ERRORS
                )
                other_counts[group] += count
        counts.extend(
            {"predicted_species": label, "count": count}
            for label, count in other_counts.items() if count
        )

    return pd.DataFrame(counts)


def species_example_images(correct_examples, mistakes, class_id):
    return pd.concat(
        [
            examples.loc[examples["true_class_id"] == class_id]
            for examples in (correct_examples, mistakes)
        ],
        ignore_index=True,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Create model plots from saved analysis CSV files."
    )
    parser.add_argument(
        "--results_dir",
        type=Path,
        required=True,
        help="Root analysis_results directory containing model/run-id folders.",
    )
    parser.add_argument(
        "--run-id",
        "--run-ids",
        "--run_id",
        "--run_ids",
        dest="run_ids",
        nargs="+",
        required=True,
        help="One or more run IDs to plot across the available model folders.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=None,
        help="Output root. Defaults to results_dir/plot_results.",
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
        "--level",
        choices=["order", "family", "genus", "species"],
        default="species",
        help="Taxonomic level used for analysis and plot input CSV names.",
    )
    parser.add_argument(
        "--gbif_reference_csv",
        type=Path,
        default=None,
        help="Optional GBIF manifest CSV containing image_path and species columns.",
    )
    parser.add_argument(
        "--image_path",
        default=None,
        help="Exact misclassified image path for a single-row GBIF comparison.",
    )
    add_ca_prediction_mode_argument(parser)

    args = parser.parse_args()
    if args.image_path is not None and args.gbif_reference_csv is None:
        parser.error("--image_path requires --gbif_reference_csv")

    run_directories = find_run_directories(
        args.results_dir, args.run_ids, args.disable_test_time_ensemble
    )
    output_root = (args.output_dir or args.results_dir / "plot_results") / args.domain
    print(f"Domain: {args.domain}")
    is_validation_dataset = args.dataset_key.lower().startswith("val")
    required_files = [
        f"{args.dataset_key}_species_hard_classes.csv",
        f"{args.dataset_key}_species_performance.csv",
        f"{args.dataset_key}_species_misclassifications.csv",
        f"{args.dataset_key}_species_correct_examples.csv",
    ]
    if is_validation_dataset:
        required_files.append("loss_history.csv")
    if args.gbif_reference_csv is not None and not args.gbif_reference_csv.is_file():
        raise FileNotFoundError(
            f"GBIF reference manifest does not exist: {args.gbif_reference_csv}"
        )
    gbif_reference = (
        pd.read_csv(args.gbif_reference_csv)
        if args.gbif_reference_csv is not None
        else None
    )
    training_support = (
        ModelPlotter.training_support_from_manifest(gbif_reference)
        if gbif_reference is not None
        else None
    )

    loss_histories = {}
    max_loss = None
    if is_validation_dataset:
        for _, _, results_dir in run_directories:
            loss_histories[results_dir] = pd.read_csv(results_dir / "loss_history.csv")
        max_loss = maximum_visible_loss(loss_histories.values(), args.domain)
        print(f"Shared maximum loss (epochs 0–{LOSS_MAX_EPOCHS[args.domain]}): {max_loss:g}")

    for model_name, run_id, results_dir in run_directories:
        output_dir = output_root / model_name / run_id
        if model_name == "consistency_aware" and results_dir != (
            args.results_dir / model_name / run_id
        ):
            output_dir /= results_dir.name
        print(f"Processing model={model_name}, run_id={run_id}")
        missing_files = [
            name for name in required_files if not (results_dir / name).is_file()
        ]
        if missing_files:
            missing_list = ", ".join(missing_files)
            raise FileNotFoundError(
                f"Missing plot input CSV(s) in {results_dir}: {missing_list}. "
                "Run the model analysis first to create these artifacts."
            )

        output_dir.mkdir(parents=True, exist_ok=True)
        plotter = ModelPlotter(output_dir, domain=args.domain)
        loss_history = loss_histories.get(results_dir)
        selected_epoch = None
        validation_history_path = results_dir / "val_history.csv"
        if is_validation_dataset and validation_history_path.is_file():
            validation_history = pd.read_csv(validation_history_path)
            if not validation_history.empty and "epoch" in validation_history.columns:
                selected_epoch = validation_history.iloc[-1]["epoch"]
        mistakes = pd.read_csv(
            results_dir / f"{args.dataset_key}_species_misclassifications.csv"
        )
        correct_examples = pd.read_csv(
            results_dir / f"{args.dataset_key}_species_correct_examples.csv"
        )
        hardest_species = pd.read_csv(
            results_dir / f"{args.dataset_key}_species_hard_classes.csv"
        )
        species_performance = pd.read_csv(
            results_dir / f"{args.dataset_key}_species_performance.csv"
        )
        all_species_predictions_path = (
            results_dir / f"{args.dataset_key}_species_all_predictions.csv"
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
                    early_stop_epoch=selected_epoch,
                    model_name=model_display_name(
                        Path(model_name) / run_id, include_ca_criterion=False
                    ),
                    max_loss=max_loss,
                )
            )
        plots.append(
            plotter.plot_hierarchical_performance_heatmap(
                species_performance,
                filename=(
                    f"{args.dataset_key}_species_hierarchical_performance_heatmap.png"
                ),
                training_support=training_support,
            )
        )
        distribution_path = (
            results_dir
            / f"{args.dataset_key}_ca_prediction_confidence_distributions.csv"
        )
        if model_name == "consistency_aware" and distribution_path.is_file():
            plots.append(
                plotter.plot_ca_prediction_confidence_distributions(
                    pd.read_csv(distribution_path),
                    filename=(
                        f"{args.dataset_key}_ca_prediction_confidence_distributions.png"
                    ),
                )
            )
        if all_species_predictions_path.is_file():
            plots.append(
                plotter.plot_true_vs_predicted_labels(
                    pd.read_csv(all_species_predictions_path),
                    level="species",
                    filename=(
                        f"{args.dataset_key}_species_true_vs_predicted.png"
                    ),
                    top_outliers=6,
                )
            )
        confusion_species_slug = args.confusion_species.lower().replace(" ", "_")
        plots.append(
            plotter.plot_species_confusion_matrix(
                mistakes,
                species_performance,
                args.confusion_species,
                filename=(
                    f"{args.dataset_key}_species_confusion_matrix_"
                    f"{confusion_species_slug}.png"
                ),
            )
        )
        for species_name in species_to_plot:
            class_id = int(
                hardest_species.loc[
                    hardest_species["class_name"] == species_name, "class_id"
                ].iloc[0]
            )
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
                    example_images=species_example_images(
                        correct_examples, mistakes, class_id
                    ),
                    dataset_label=dataset_label_for_key(args.dataset_key),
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
        if gbif_reference is not None:
            plots.append(
                plotter.plot_cross_dataset_species_examples(
                    mistakes,
                    gbif_reference,
                    filename=f"{args.dataset_key}_species_gbif_comparison.png",
                    image_path=args.image_path,
                    dataset_name=args.dataset_key,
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

    output_root.mkdir(parents=True, exist_ok=True)
    comparison_table = create_comparison_table(
        run_directories,
        output_root,
        domain=args.domain,
    )
    if comparison_table is not None:
        print(f"Saved {comparison_table}")
    else:
        print("No evaluation history CSVs found for the requested runs.")

    gbif_comparison_table = create_gbif_model_comparison_table(
        run_directories,
        output_root,
        domain=args.domain,
        ca_prediction_mode=next(
            (
                results_dir.name
                for model_name, run_id, results_dir in run_directories
                if model_name == "consistency_aware"
                and results_dir != args.results_dir / model_name / run_id
            ),
            None,
        ),
    )
    if gbif_comparison_table is not None:
        print(f"Saved {gbif_comparison_table}")


if __name__ == "__main__":
    main()