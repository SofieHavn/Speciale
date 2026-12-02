import argparse
import json
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from modeling.plotting.plotting import ModelPlotter


def read_species_file(path):
    species = [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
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

    if parts[0].lower() in {"ip102", "bjerge"}:
        name = "IP102" if parts[0].lower() == "ip102" else "TL"

        if (
            len(parts) == 3
            and parts[1] in {"pad", "resize", "discard"}
            and parts[2] == "test"
        ):
            return f"{name} ({parts[1]})"

        return " ".join([name, *parts[1:]])

    return " ".join([
        parts[0].upper() if len(parts[0]) <= 4 else parts[0].capitalize(),
        *parts[1:],
    ])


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


def reconstruct_external_performance(
    run_dir,
    dataset_key,
    manifest_path,
    hierarchy_path,
    tree_path,
):
    levels = ("order", "family", "genus", "species")

    manifest = pd.read_csv(
        manifest_path,
        usecols=["image_path", "label_id"],
    ).drop_duplicates()

    if manifest["image_path"].duplicated().any():
        raise ValueError(
            f"External manifest has conflicting labels for an image: "
            f"{manifest_path}"
        )

    hierarchy = pd.read_csv(
        hierarchy_path,
        usecols=["label_id", *levels],
    )

    hierarchy = hierarchy.drop_duplicates("label_id")

    manifest = manifest.merge(
        hierarchy,
        on="label_id",
        how="left",
        validate="many_to_one",
    )

    predictions = None

    for level in levels:
        path = run_dir / f"{dataset_key}_{level}_all_predictions.csv"

        data = pd.read_csv(
            path,
            usecols=[
                "dataset_index",
                "image_path",
                "predicted_class_id",
                f"predicted_{level}",
            ],
        )

        if (
            data["dataset_index"].isna().any()
            or data["dataset_index"].duplicated().any()
        ):
            raise ValueError(
                f"Invalid or duplicate dataset_index in {path}"
            )

        if (
            data["image_path"].isna().any()
            or data[f"predicted_{level}"].isna().any()
        ):
            raise ValueError(
                f"Missing prediction names or image paths in {path}"
            )

        ids = pd.to_numeric(
            data["predicted_class_id"],
            errors="raise",
        )

        if (
            ids.isna().any()
            or (ids < 0).any()
            or (ids % 1 != 0).any()
        ):
            raise ValueError(
                f"Invalid predicted class IDs in {path}"
            )

        data["predicted_class_id"] = ids.astype(int)

        data = data.rename(
            columns={
                "predicted_class_id": f"{level}_prediction_id"
            }
        )

        if predictions is None:
            predictions = data

        else:
            predictions = predictions.merge(
                data,
                on="dataset_index",
                how="outer",
                validate="one_to_one",
                suffixes=("", "_other"),
                indicator=True,
            )

            if (
                not predictions["_merge"].eq("both").all()
                or not predictions["image_path"].eq(
                    predictions["image_path_other"]
                ).all()
            ):
                raise ValueError(
                    f"Prediction rows do not match across levels: {path}"
                )

            predictions = predictions.drop(
                columns=["image_path_other", "_merge"]
            )

    predictions = predictions.merge(
        manifest,
        on="image_path",
        how="left",
        validate="many_to_one",
    )

    if predictions[["label_id", *levels]].isna().any().any():
        raise ValueError(
            f"External manifest or taxonomy is missing labels "
            f"for predictions in {run_dir}"
        )

    for level in levels:
        predictions[level] = (
            predictions[level].astype(str).str.strip()
        )

        if predictions[level].eq("").any():
            raise ValueError(
                f"External taxonomy contains empty {level} labels "
                f"in {hierarchy_path}"
            )

        predictions[f"{level}_accuracy"] = (
            predictions[level]
            == predictions[f"predicted_{level}"].astype(str).str.strip()
        )

    predictions["fpa"] = predictions[
        [f"{level}_accuracy" for level in levels]
    ].all(axis=1)

    with tree_path.open(encoding="utf-8") as file:
        tree = json.load(file)

    if not isinstance(tree, list) or not tree or any(
        not isinstance(path, list)
        or len(path) != len(levels)
        or any(
            not isinstance(value, int) or value < 0
            for value in path
        )
        for path in tree
    ):
        raise ValueError(
            f"Invalid prediction tree: {tree_path}"
        )

    valid_paths = {tuple(path) for path in tree}

    predictions["tice"] = [
        tuple(path) not in valid_paths
        for path in predictions[
            [f"{level}_prediction_id" for level in levels]
        ].itertuples(index=False, name=None)
    ]

    metrics = [
        f"{level}_accuracy" for level in levels
    ] + ["fpa", "tice"]

    result = predictions.groupby(
        "species",
        sort=False,
    )[metrics].mean()

    result.insert(
        0,
        "support",
        predictions.groupby("species", sort=False).size(),
    )

    return result.rename_axis("class_name").reset_index()


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Plot the hierarchical performance heatmap "
            "for each model run."
        )
    )

    parser.add_argument(
        "--results_dir",
        type=Path,
        required=True,
        help="Root analysis_results directory containing model/run folders.",
    )

    parser.add_argument(
        "--output_dir",
        type=Path,
        default=None,
        help=(
            "Output folder; defaults to "
            "results_dir/plots/<domain>/performance_heatmaps."
        ),
    )

    parser.add_argument(
        "--runs",
        nargs="+",
        required=True,
        help=(
            "Run directories relative to results_dir, "
            "e.g. vanilla_single/100_epochs or "
            "consistency_aware/ca_a0.25_b0.75/raw. "
            "If the prediction mode is omitted for a "
            "consistency-aware run, raw results are used when present. "
            "Runs without species performance files are skipped."
        ),
    )

    parser.add_argument(
        "--domain",
        choices=["plants", "insects"],
        default="insects",
    )

    parser.add_argument(
        "--dataset_key",
        default="gbif_test",
    )

    parser.add_argument(
        "--train_csv",
        type=Path,
        default=None,
        help=(
            "Training manifest with a species column; "
            "adds (n=x) training support to labels."
        ),
    )

    parser.add_argument(
        "--no_overall",
        action="store_true",
        help="Omit the aggregated 'All species' row.",
    )

    parser.add_argument(
        "--no-support",
        "--no_support",
        action="store_true",
        help="Hide training-support counts in species labels.",
    )

    parser.add_argument(
        "--model_labels",
        nargs="+",
        default=None,
        help=(
            "Display names for the runs, in order; "
            "defaults to names derived from the run path."
        ),
    )

    parser.add_argument(
        "--ip102_manifest",
        "--cnw_manifest",
        dest="external_manifest",
        type=Path,
        help=(
            "External image manifest used to reconstruct "
            "unseen-species metrics."
        ),
    )

    parser.add_argument(
        "--ip102_hierarchy",
        "--cnw_hierarchy",
        dest="external_hierarchy",
        type=Path,
        help=(
            "External taxonomy CSV used to reconstruct "
            "unseen-species metrics."
        ),
    )

    parser.add_argument(
        "--prediction_tree",
        type=Path,
        help="Model prediction tree JSON used to reconstruct TICE.",
    )

    selection = parser.add_mutually_exclusive_group()

    selection.add_argument(
        "--species_file",
        type=Path,
        default=None,
        help=(
            "Text file with one species per line; rows follow "
            "the file order. Missing external species are "
            "reconstructed from per-level predictions using "
            "the IP102 or CNW manifest and hierarchy arguments, "
            "and --prediction_tree."
        ),
    )

    selection.add_argument(
        "--top_n",
        type=int,
        default=30,
        help=(
            "Plot the N species with the lowest "
            "species accuracy (default: 30)."
        ),
    )

    args = parser.parse_args()

    runs = [Path(run) for run in args.runs]

    if (
        args.model_labels is not None
        and len(args.model_labels) != len(runs)
    ):
        parser.error(
            "--model_labels must have one name per run"
        )

    if len(set(runs)) != len(runs):
        parser.error("Each run must be specified only once")

    performance_paths = []

    for run in runs:
        if (
            run.is_absolute()
            or ".." in run.parts
            or len(run.parts) < 2
        ):
            parser.error(
                f"Run must be a relative model/run directory: {run}"
            )

        performance_path = _species_performance_path(
            args.results_dir,
            run,
            args.dataset_key,
        )

        performance_paths.append(performance_path)

    if not any(path.is_file() for path in performance_paths):
        raise FileNotFoundError(
            "No species performance files found:\n"
            + "\n".join(str(path) for path in performance_paths)
        )

    output_dir = (
        args.output_dir
        or args.results_dir
        / "plots"
        / args.domain
        / "performance_heatmaps"
    )

    species = (
        read_species_file(args.species_file)
        if args.species_file
        else None
    )

    training_support = None

    if args.train_csv is not None and not args.no_support:
        manifest = pd.read_csv(args.train_csv)

        training_support = (
            ModelPlotter.training_support_from_manifest(manifest)
        )

    selection_name = (
        f"selected_{args.species_file.stem}"
        if species is not None
        else f"top{args.top_n}"
    )

    plotter = ModelPlotter(
        output_dir,
        domain=args.domain,
    )

    for index, (run, performance_path) in enumerate(
        zip(runs, performance_paths)
    ):
        if not performance_path.is_file():
            print(
                f"Skipped {run}: missing species performance: "
                f"{performance_path}",
                file=sys.stderr,
            )
            continue

        performance = pd.read_csv(performance_path)
        run_species = species

        if species is not None:
            supported_species = set(
                performance.loc[
                    performance["support"] > 0,
                    "class_name",
                ]
            )

            missing_species = [
                name for name in species
                if name not in supported_species
            ]

            if (
                missing_species
                and args.dataset_key.startswith(("ip102_", "cnw_"))
            ):
                if not all((
                    args.external_manifest,
                    args.external_hierarchy,
                    args.prediction_tree,
                )):
                    raise ValueError(
                        "Reconstructing missing species requires "
                        "a dataset manifest, a hierarchy CSV, "
                        "and --prediction_tree, plus the saved "
                        "per-level all_predictions CSVs."
                    )

                print(
                    f"{run}: reconstructing {args.dataset_key} "
                    "species metrics from saved predictions; "
                    "an <UNK> prediction is not an exact species match."
                )

                performance = reconstruct_external_performance(
                    performance_path.parent,
                    args.dataset_key,
                    args.external_manifest,
                    args.external_hierarchy,
                    args.prediction_tree,
                )

                supported_species = set(
                    performance.loc[
                        performance["support"] > 0,
                        "class_name",
                    ]
                )

                missing_species = [
                    name for name in species
                    if name not in supported_species
                ]

            if missing_species:
                print(
                    f"{run}: selected species without positive "
                    f"support, omitting: {', '.join(missing_species)}"
                )

            run_species = [
                name for name in species
                if name in supported_species
            ]

            if not run_species:
                print(
                    f"Skipped {run}: none of the selected species "
                    "have positive support."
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
                f"Hierarchical performance on "
                f"{dataset_display_name(args.dataset_key)}: "
                f"{args.model_labels[index] if args.model_labels else model_display_name(run)}"
            ),
        )

        print(
            f"Saved {path}"
            if path
            else f"Skipped {run}: no species with positive support."
        )


if __name__ == "__main__":
    main()