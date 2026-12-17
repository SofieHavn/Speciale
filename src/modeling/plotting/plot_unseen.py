import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from performance_heatmap import (
    LEVELS,
    BBOX_COLUMNS,
    read_species_file,
    load_cnw_manifest,
    load_ip102_manifest,
    load_external_predictions,
    parse_cnw_bboxes,
    dataset_display_name,
    model_display_name,
)


HIGHER = ("order", "family", "genus")

METRICS = [
    "order_accuracy",
    "family_accuracy",
    "genus_accuracy",
    "fpa3",
    "tice3",
]

LABELS = [
    "Order acc",
    "Family acc",
    "Genus acc",
    "FPA_3",
    "TICE_3",
]


def evaluate(
    run_dir,
    dataset_key,
    manifest_path,
    hierarchy_path,
    tree_path,
    species,
):
    predictions = load_external_predictions(
        run_dir,
        dataset_key,
    )

    if dataset_key.startswith("cnw_"):
        manifest = load_cnw_manifest(
            manifest_path,
            hierarchy_path,
        )

        predictions = parse_cnw_bboxes(predictions)

        keys = [
            "image_path",
            *BBOX_COLUMNS,
        ]

    elif dataset_key.startswith("ip102_"):
        manifest = load_ip102_manifest(
            manifest_path,
            hierarchy_path,
        )

        keys = ["image_path"]

    else:
        raise ValueError(
            f"Unsupported dataset: {dataset_key}"
        )

    n = len(predictions)

    predictions = predictions.merge(
        manifest,
        on=keys,
        how="left",
        validate="many_to_one",
        indicator=True,
    )

    if (
        len(predictions) != n
        or not predictions["_merge"].eq("both").all()
    ):
        raise ValueError(
            "Predictions could not all be matched "
            "to the manifest."
        )

    if predictions[list(HIGHER)].isna().any().any():
        raise ValueError(
            "Missing higher-level taxonomy "
            "after manifest join."
        )

    names = (
        predictions["species"]
        .astype("string")
        .str.strip()
    )

    print(
        f"{dataset_key}: {n} matched predictions; "
        f"{names.isna().sum()} without species labels."
    )

    # Retain all observations with a species label.
    # Both seen and unseen species are included.

    predictions = predictions.loc[
        names.notna() & names.ne("")
    ].copy()

    predictions["species"] = names.loc[
        predictions.index
    ]

    print(
        f"Observations included in overall performance: "
        f"{len(predictions)}"
    )

    # Calculate accuracy at the three higher
    # taxonomic levels.

    for level in HIGHER:
        truth = (
            predictions[level]
            .astype("string")
            .str.strip()
        )

        if truth.eq("").any():
            raise ValueError(
                f"Empty {level} label."
            )

        predictions[f"{level}_accuracy"] = truth.eq(
            predictions[f"predicted_{level}"]
            .astype("string")
            .str.strip()
        )

    # FPA_3:
    # Order, family and genus must all be correct
    # for the same observation.

    predictions["fpa3"] = predictions[
        METRICS[:3]
    ].all(axis=1)

    # TICE_3:
    # Taxonomic inconsistency across order,
    # family and genus only.

    with tree_path.open(encoding="utf-8") as file:
        tree = json.load(file)

    # Validate the original four-level prediction tree.

    if (
        not isinstance(tree, list)
        or not tree
        or any(
            not isinstance(path, list)
            or len(path) != len(LEVELS)
            or any(
                not isinstance(value, int)
                or value < 0
                for value in path
            )
            for path in tree
        )
    ):
        raise ValueError(
            f"Invalid prediction tree: {tree_path}"
        )

    # Remove the species level from all valid paths.

    valid_paths = {
        tuple(path[:3])
        for path in tree
    }

    # Check whether each predicted three-level
    # path exists in the truncated prediction tree.

    predictions["tice3"] = [
        path not in valid_paths
        for path in predictions[
            [
                f"{level}_prediction_id"
                for level in HIGHER
            ]
        ].itertuples(
            index=False,
            name=None,
        )
    ]

    # Separate seen and unseen species.
    # The species file must contain all unseen species
    # for the seen-species aggregate to be correct.

    unseen_mask = predictions["species"].isin(species)

    seen_predictions = predictions.loc[
        ~unseen_mask
    ]

    unseen_predictions = predictions.loc[
        unseen_mask
    ]

    print(
        f"All species support: {len(predictions)}"
    )

    print(
        f"Seen species support: {len(seen_predictions)}"
    )

    print(
        f"Unseen species support: {len(unseen_predictions)}"
    )

    # Overall performance including unseen species.
    # All metrics are weighted by test support.

    rows = [
        {
            "class_name": "All species (incl. unseen)",
            "support": len(predictions),
            **predictions[METRICS].mean().to_dict(),
        },
        {
            "class_name": "All species (excl. unseen)",
            "support": len(seen_predictions),
            **seen_predictions[METRICS].mean().to_dict(),
        },
        {
            "class_name": "All species (only unseen)",
            "support": len(unseen_predictions),
            **unseen_predictions[METRICS].mean().to_dict(),
        },
    ]

    # Calculate individual performance only for
    # the selected unseen species.
    # Retain species with zero test support.

    for name in species:
        subset = predictions.loc[
            predictions["species"].eq(name)
        ]

        rows.append({
            "class_name": name,
            "support": len(subset),
            **subset[METRICS].mean().to_dict(),
        })

    return pd.DataFrame(rows)


def plot(result, output, title):
    """
    Plot unseen-species performance using the
    visual style of the original performance heatmap.

    The first three rows summarize all, seen and unseen species.
    """

    # Summary rows are placed first by evaluate().

    result = result.reset_index(drop=True)

    values = result[METRICS].to_numpy(
        dtype=float
    )

    # Invert TICE_3 for coloring only.
    # The displayed values remain actual TICE_3 values.

    quality_values = values.copy()

    tice_column = METRICS.index("tice3")

    quality_values[:, tice_column] = (
        1.0 - values[:, tice_column]
    )

    cmap = plt.get_cmap("PiYG").copy()

    # Missing test support is shown in gray.

    cmap.set_bad("#dddddd")

    fig, ax = plt.subplots(
        figsize=(
            10,
            max(6, len(result) * 0.3),
        )
    )

    image = ax.imshow(
        np.ma.masked_invalid(quality_values),
        aspect="auto",
        cmap=cmap,
        vmin=0.0,
        vmax=1.0,
    )

    ax.set_xticks(
        range(len(LABELS))
    )

    ax.set_xticklabels(LABELS)

    ax.set_yticks(
        range(len(result))
    )

    # Display species names with test support.

    ax.set_yticklabels([
        f"{row.class_name} (n={row.support:,})"
        for row in result.itertuples()
    ])

    ax.set_title(title)

    ax.set_xlabel("Metric")
    ax.set_ylabel("Species")

    ax.tick_params(
        axis="x",
        labelrotation=45,
    )

    for label in ax.get_xticklabels():
        label.set_horizontalalignment("right")

    # Separate the summary rows from individual unseen species.

    ax.axhline(
        2.5,
        color="black",
        linewidth=2,
    )

    # Highlight the summary rows.

    for label in ax.get_yticklabels()[:3]:
        label.set_fontweight("bold")

    # Annotate cells using actual metric values.

    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            value = values[i, j]

            text = (
                f"{value:.2f}"
                if np.isfinite(value)
                else "—"
            )

            ax.text(
                j,
                i,
                text,
                ha="center",
                va="center",
                fontweight=(
                    "bold"
                    if i < 3
                    else None
                ),
            )

    colorbar = fig.colorbar(
        image,
        ax=ax,
    )

    colorbar.set_label(
        "Normalized score"
    )

    # Explain missing values if any species
    # have zero test support.

    if not np.isfinite(values).all():
        fig.text(
            0.5,
            0.01,
            "— = No test support",
            ha="center",
            fontsize=9,
        )

        fig.tight_layout(
            rect=(0, 0.035, 1, 1)
        )

    else:
        fig.tight_layout()

    # Append extensions instead of using with_suffix(),
    # since model names may contain decimal points.

    fig.savefig(
        Path(f"{output}.png"),
        dpi=300,
        bbox_inches="tight",
    )

    fig.savefig(
        Path(f"{output}.pdf"),
        bbox_inches="tight",
    )

    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Plot hierarchical performance "
            "on unseen species."
        )
    )

    parser.add_argument(
        "--results_dir",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--output_dir",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--dataset_key",
        required=True,
    )

    parser.add_argument(
        "--species_file",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--hierarchy",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--prediction_tree",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--runs",
        nargs="+",
        required=True,
    )

    args = parser.parse_args()

    species = list(
        dict.fromkeys(
            read_species_file(args.species_file)
        )
    )

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        f"Output directory: {args.output_dir}",
        flush=True,
    )

    for run_name in args.runs:
        run = Path(run_name)

        if (
            run.is_absolute()
            or ".." in run.parts
        ):
            parser.error(
                "Runs must be relative paths "
                "inside results_dir."
            )

        result = evaluate(
            args.results_dir / run,
            args.dataset_key,
            args.manifest,
            args.hierarchy,
            args.prediction_tree,
            species,
        )

        print(
            result.to_string(index=False)
        )

        output = args.output_dir / (
            f"{'_'.join(run.parts)}_"
            f"{args.dataset_key}_"
            f"unseen_{args.species_file.stem}"
        )

        result.to_csv(
            Path(f"{output}.csv"),
            index=False,
        )

        title = (
            "Hierarchical performance on unseen species: "
            f"{dataset_display_name(args.dataset_key)}: "
            f"{model_display_name(run)}"
        )

        plot(
            result,
            output,
            title,
        )

        print(
            f"Saved {output}.png, .pdf and .csv"
        )


if __name__ == "__main__":
    main()