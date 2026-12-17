import argparse
import json
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from modeling.plotting.plotting import ModelPlotter


LEVELS = ("order", "family", "genus", "species")
BBOX_COLUMNS = ["left", "top", "right", "bottom"]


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


def model_display_name(run, include_ca_criterion=True):
    if run.parts[0] in MODEL_NAMES:
        return MODEL_NAMES[run.parts[0]]

    if run.parts[0] == "consistency_aware":
        if not include_ca_criterion:
            return "Consistency-aware"
        criterion = (
            "wAF1" if "macrof1" in "/".join(run.parts) else "loss"
        )
        return f"Consistency-aware ({criterion})"

    return "/".join(run.parts)


def dataset_display_name(dataset_key):
    parts = dataset_key.split("_")

    dataset_names = {
        "ip102": "IP102",
        "bjerge": "TL",
        "cnw": "CNW",
    }

    if parts[0].lower() in dataset_names:
        name = dataset_names[parts[0].lower()]

        if (
            len(parts) == 3
            and parts[1] in {"pad", "resize", "discard"}
            and parts[2] == "test"
        ):
            return f"{name} ({parts[1]})"

        return " ".join([name, *parts[1:]])

    return " ".join([
        parts[0].upper()
        if len(parts[0]) <= 4
        else parts[0].capitalize(),
        *parts[1:],
    ])


def _species_performance_path(results_dir, run, dataset_key):
    filename = f"{dataset_key}_species_performance.csv"
    path = results_dir / run / filename

    if (
        path.is_file()
        or run.parts[0] not in {
            "consistency_aware",
            "consistency-aware",
        }
        or run.parts[-1] in {"raw", "ensemble"}
    ):
        return path

    raw_path = results_dir / run / "raw" / filename

    return raw_path if raw_path.is_file() else path


def load_ip102_manifest(manifest_path, hierarchy_path):
    """
    Load the original IP102 image labels and taxonomy.
    """

    manifest = pd.read_csv(
        manifest_path,
        usecols=["image_path", "label_id"],
    ).drop_duplicates()

    if manifest["image_path"].duplicated().any():
        raise ValueError(
            f"IP102 manifest has conflicting labels for an image: "
            f"{manifest_path}"
        )

    hierarchy = pd.read_csv(
        hierarchy_path,
        usecols=["label_id", *LEVELS],
    )

    hierarchy = hierarchy.drop_duplicates("label_id")

    manifest = manifest.merge(
        hierarchy,
        on="label_id",
        how="left",
        validate="many_to_one",
    )

    return manifest


def load_cnw_manifest(manifest_path, hierarchy_path):
    """
    Load the original CNW bounding boxes and taxonomy.

    CNW hierarchy_id corresponds to scientific_label_id
    in the hierarchy CSV.
    """

    manifest = pd.read_csv(
        manifest_path,
        usecols=[
            "image_path",
            "hierarchy_id",
            *BBOX_COLUMNS,
        ],
    ).drop_duplicates()

    hierarchy = pd.read_csv(
        hierarchy_path,
        usecols=[
            "scientific_label_id",
            *LEVELS,
        ],
    ).drop_duplicates()

    if hierarchy["scientific_label_id"].duplicated().any():
        duplicates = hierarchy.loc[
            hierarchy["scientific_label_id"].duplicated(
                keep=False
            )
        ]

        raise ValueError(
            "CNW hierarchy contains conflicting taxonomy "
            f"for scientific_label_id:\n{duplicates}"
        )

    manifest = manifest.merge(
        hierarchy,
        left_on="hierarchy_id",
        right_on="scientific_label_id",
        how="left",
        validate="many_to_one",
    )

    match_columns = [
        "image_path",
        *BBOX_COLUMNS,
    ]

    if manifest[match_columns].isna().any().any():
        raise ValueError(
            f"CNW manifest contains missing image paths "
            f"or bounding box coordinates: {manifest_path}"
        )

    if manifest.duplicated(match_columns).any():
        duplicates = manifest.loc[
            manifest.duplicated(
                match_columns,
                keep=False,
            )
        ]

        raise ValueError(
            "CNW manifest contains conflicting labels "
            f"for the same bounding box:\n{duplicates.head(20)}"
        )

    return manifest


def parse_cnw_bboxes(predictions):
    """
    Convert saved bounding box strings such as:

    Bbox(left=1236, top=77, right=1311, bottom=143)

    into separate coordinate columns.
    """

    pattern = (
        r"^\s*Bbox\("
        r"\s*left\s*=\s*(?P<left>-?\d+),"
        r"\s*top\s*=\s*(?P<top>-?\d+),"
        r"\s*right\s*=\s*(?P<right>-?\d+),"
        r"\s*bottom\s*=\s*(?P<bottom>-?\d+)"
        r"\s*\)\s*$"
    )

    coordinates = (
        predictions["bbox"]
        .astype(str)
        .str.extract(pattern)
    )

    if coordinates.isna().any().any():
        invalid = predictions.loc[
            coordinates.isna().any(axis=1),
            ["image_path", "bbox"],
        ]

        raise ValueError(
            "Could not parse CNW bounding boxes:\n"
            f"{invalid.head(20)}"
        )

    coordinates = coordinates.astype("int64")

    predictions = predictions.copy()

    for column in BBOX_COLUMNS:
        predictions[column] = coordinates[column]

    return predictions


def load_external_predictions(run_dir, dataset_key):
    """
    Load and combine predictions from all four
    taxonomic levels.
    """

    is_cnw = dataset_key.startswith("cnw_")

    predictions = None

    for level in LEVELS:
        path = (
            run_dir
            / f"{dataset_key}_{level}_all_predictions.csv"
        )

        columns = [
            "dataset_index",
            "image_path",
            "predicted_class_id",
            f"predicted_{level}",
        ]

        if is_cnw:
            columns.append("bbox")

        data = pd.read_csv(
            path,
            usecols=columns,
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

        if is_cnw and data["bbox"].isna().any():
            raise ValueError(
                f"Missing bounding boxes in {path}"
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
                    f"Prediction rows do not match "
                    f"across levels: {path}"
                )

            drop_columns = [
                "image_path_other",
                "_merge",
            ]

            if is_cnw:
                if not predictions["bbox"].eq(
                    predictions["bbox_other"]
                ).all():
                    raise ValueError(
                        f"Bounding boxes do not match "
                        f"across levels: {path}"
                    )

                drop_columns.append("bbox_other")

            predictions = predictions.drop(
                columns=drop_columns
            )

    return predictions


def reconstruct_external_performance(
    run_dir,
    dataset_key,
    manifest_path,
    hierarchy_path,
    tree_path,
):
    """
    Reconstruct species-level hierarchical performance
    for external datasets, including unseen species.

    Supported datasets:
        - IP102
        - CNW
    """

    is_cnw = dataset_key.startswith("cnw_")
    is_ip102 = dataset_key.startswith("ip102_")

    if is_cnw:
        manifest = load_cnw_manifest(
            manifest_path,
            hierarchy_path,
        )

        match_columns = [
            "image_path",
            *BBOX_COLUMNS,
        ]

    elif is_ip102:
        manifest = load_ip102_manifest(
            manifest_path,
            hierarchy_path,
        )

        match_columns = ["image_path"]

    else:
        raise ValueError(
            f"Unsupported external dataset: {dataset_key}"
        )

    predictions = load_external_predictions(
        run_dir,
        dataset_key,
    )

    if is_cnw:
        predictions = parse_cnw_bboxes(predictions)

    number_of_predictions = len(predictions)

    predictions = predictions.merge(
        manifest,
        on=match_columns,
        how="left",
        validate="many_to_one",
        indicator=True,
    )

    unmatched = predictions["_merge"].ne("both")

    if unmatched.any():
        examples = predictions.loc[
            unmatched,
            match_columns,
        ].head(20)

        raise ValueError(
            f"{unmatched.sum()} predictions could not be "
            f"matched to the original {dataset_key} manifest "
            f"in {run_dir}:\n{examples}"
        )

    predictions = predictions.drop(columns="_merge")

    if len(predictions) != number_of_predictions:
        raise ValueError(
            "The number of predictions changed during "
            "manifest reconstruction."
        )

    # if predictions[list(LEVELS)].isna().any().any():
    #     raise ValueError(
    #         f"External manifest or taxonomy is missing "
    #         f"labels for predictions in {run_dir}"
    #     )
    # missing = predictions[list(LEVELS)].isna().any(axis=1)

    # if missing.any():
    #     print(f"Total predictions: {len(predictions)}")
    #     print(f"Predictions with missing taxonomy: {missing.sum()}")

    #     print("\nMissing labels per level:")
    #     print(predictions[list(LEVELS)].isna().sum())

    #     print("\nMissing taxonomy by hierarchy ID:")
    #     print(
    #         predictions.loc[missing, "hierarchy_id"]
    #         .value_counts()
    #         .to_string()
    #     )

    #     print("\nExamples of missing taxonomy:")
    #     print(
    #         predictions.loc[
    #             missing,
    #             [
    #                 "image_path",
    #                 "hierarchy_id",
    #                 "scientific_label_id",
    #                 *LEVELS,
    #             ],
    #         ].head(20).to_string(index=False)
    #     )

    #     raise ValueError(
    #         f"External manifest or taxonomy is missing "
    #         f"labels for predictions in {run_dir}"
    #     )

    # print(
    #     f"{run_dir.name}: successfully matched "
    #     f"{len(predictions)} predictions to original "
    #     f"{dataset_key} labels."
    # )
    if is_cnw:
        missing_species = predictions["species"].isna()

        if missing_species.any():
            print(
                f"Excluding {missing_species.sum()} CNW observations "
                "without a species label from species-level heatmaps."
            )

            predictions = predictions.loc[
                ~missing_species
            ].copy()

    if predictions[list(LEVELS)].isna().any().any():
        raise ValueError(
            f"External manifest or taxonomy is missing "
            f"labels for predictions in {run_dir}"
        )

    # Calculate accuracy at each taxonomic level.

    for level in LEVELS:
        predictions[level] = (
            predictions[level]
            .astype(str)
            .str.strip()
        )

        if predictions[level].eq("").any():
            raise ValueError(
                f"External taxonomy contains empty "
                f"{level} labels in {hierarchy_path}"
            )

        predictions[f"{level}_accuracy"] = (
            predictions[level]
            == predictions[f"predicted_{level}"]
            .astype(str)
            .str.strip()
        )

    # Full Path Accuracy.

    predictions["fpa"] = predictions[
        [f"{level}_accuracy" for level in LEVELS]
    ].all(axis=1)

    # Taxonomic Inconsistency Error.

    with tree_path.open(encoding="utf-8") as file:
        tree = json.load(file)

    if not isinstance(tree, list) or not tree or any(
        not isinstance(path, list)
        or len(path) != len(LEVELS)
        or any(
            not isinstance(value, int) or value < 0
            for value in path
        )
        for path in tree
    ):
        raise ValueError(
            f"Invalid prediction tree: {tree_path}"
        )

    valid_paths = {
        tuple(path)
        for path in tree
    }

    predictions["tice"] = [
        tuple(path) not in valid_paths
        for path in predictions[
            [
                f"{level}_prediction_id"
                for level in LEVELS
            ]
        ].itertuples(
            index=False,
            name=None,
        )
    ]

    # Aggregate performance by original species name.

    metrics = [
        f"{level}_accuracy"
        for level in LEVELS
    ] + [
        "fpa",
        "tice",
    ]

    grouped = predictions.groupby(
        "species",
        sort=False,
    )

    result = grouped[metrics].mean()

    result.insert(
        0,
        "support",
        grouped.size(),
    )

    return result.rename_axis(
        "class_name"
    ).reset_index()


def reconstruct_ip102_performance(
    run_dir,
    dataset_key,
    manifest_path,
    hierarchy_path,
    tree_path,
):
    """
    Backward-compatible wrapper for the original
    IP102 reconstruction function.
    """

    return reconstruct_external_performance(
        run_dir,
        dataset_key,
        manifest_path,
        hierarchy_path,
        tree_path,
    )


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
        help=(
            "Root analysis_results directory containing "
            "model/run folders."
        ),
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
            "consistency-aware run, raw results are used "
            "when present. Runs without species performance "
            "files are skipped."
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

    # Original IP102 arguments.

    parser.add_argument(
        "--ip102_manifest",
        type=Path,
        help=(
            "IP102 image manifest used to reconstruct "
            "unseen-species metrics."
        ),
    )

    parser.add_argument(
        "--ip102_hierarchy",
        type=Path,
        help=(
            "IP102 taxonomy CSV used to reconstruct "
            "unseen-species metrics."
        ),
    )

    # New CNW arguments.

    parser.add_argument(
        "--cnw_manifest",
        type=Path,
        help=(
            "CNW bounding box manifest used to reconstruct "
            "unseen-species metrics."
        ),
    )

    parser.add_argument(
        "--cnw_hierarchy",
        type=Path,
        help=(
            "CNW taxonomy CSV used to reconstruct "
            "unseen-species metrics."
        ),
    )

    parser.add_argument(
        "--prediction_tree",
        type=Path,
        help=(
            "Model prediction tree JSON used to reconstruct TICE."
        ),
    )

    selection = parser.add_mutually_exclusive_group()

    selection.add_argument(
        "--species_file",
        type=Path,
        default=None,
        help=(
            "Text file with one species per line; "
            "rows follow the file order. Missing IP102 "
            "and CNW species are reconstructed from "
            "saved per-level predictions."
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

    runs = [
        Path(run)
        for run in args.runs
    ]

    if (
        args.model_labels is not None
        and len(args.model_labels) != len(runs)
    ):
        parser.error(
            "--model_labels must have one name per run"
        )

    if len(set(runs)) != len(runs):
        parser.error(
            "Each run must be specified only once"
        )

    performance_paths = []

    for run in runs:
        if (
            run.is_absolute()
            or ".." in run.parts
            or len(run.parts) < 2
        ):
            parser.error(
                f"Run must be a relative model/run directory: "
                f"{run}"
            )

        performance_path = _species_performance_path(
            args.results_dir,
            run,
            args.dataset_key,
        )

        performance_paths.append(
            performance_path
        )

    if not any(
        path.is_file()
        for path in performance_paths
    ):
        raise FileNotFoundError(
            "No species performance files found:\n"
            + "\n".join(
                str(path)
                for path in performance_paths
            )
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

    if (
        args.train_csv is not None
        and not args.no_support
    ):
        manifest = pd.read_csv(
            args.train_csv
        )

        training_support = (
            ModelPlotter.training_support_from_manifest(
                manifest
            )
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

        performance = pd.read_csv(
            performance_path
        )

        run_species = species

        if species is not None:
            supported_species = set(
                performance.loc[
                    performance["support"] > 0,
                    "class_name",
                ]
            )

            missing_species = [
                name
                for name in species
                if name not in supported_species
            ]

            # Reconstruct unseen species for IP102 or CNW.

            if (
                missing_species
                and args.dataset_key.startswith(
                    ("ip102_", "cnw_")
                )
            ):
                if args.dataset_key.startswith("ip102_"):
                    manifest_path = args.ip102_manifest
                    hierarchy_path = args.ip102_hierarchy

                    if not all((
                        manifest_path,
                        hierarchy_path,
                        args.prediction_tree,
                    )):
                        raise ValueError(
                            "Reconstructing missing IP102 "
                            "species requires --ip102_manifest, "
                            "--ip102_hierarchy, and "
                            "--prediction_tree."
                        )

                else:
                    manifest_path = args.cnw_manifest
                    hierarchy_path = args.cnw_hierarchy

                    if not all((
                        manifest_path,
                        hierarchy_path,
                        args.prediction_tree,
                    )):
                        raise ValueError(
                            "Reconstructing missing CNW "
                            "species requires --cnw_manifest, "
                            "--cnw_hierarchy, and "
                            "--prediction_tree."
                        )

                print(
                    f"{run}: reconstructing "
                    f"{args.dataset_key} species metrics "
                    "from saved predictions; "
                    "an <UNK> prediction is not an exact "
                    "species match."
                )

                performance = reconstruct_external_performance(
                    performance_path.parent,
                    args.dataset_key,
                    manifest_path,
                    hierarchy_path,
                    args.prediction_tree,
                )

                supported_species = set(
                    performance.loc[
                        performance["support"] > 0,
                        "class_name",
                    ]
                )

                missing_species = [
                    name
                    for name in species
                    if name not in supported_species
                ]

                selected_performance = performance.loc[
                    performance["class_name"].isin(species)
                ]

                print(
                    selected_performance.to_string(
                        index=False
                    )
                )

            if missing_species:
                print(
                    f"{run}: selected species without "
                    f"positive support, omitting: "
                    f"{', '.join(missing_species)}"
                )

            run_species = [
                name
                for name in species
                if name in supported_species
            ]

            if not run_species:
                print(
                    f"Skipped {run}: none of the selected "
                    "species have positive support."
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