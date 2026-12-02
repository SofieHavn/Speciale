#!/bin/bash
#SBATCH --job-name=debug_cnw_support
#SBATCH --output=debug_cnw_support_%j.out
#SBATCH --error=debug_cnw_support_%j.err
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G

set -euo pipefail

cd /home/gdx888/Speciale

module load python/3.10.18
source .venv/bin/activate

python -u - <<'PY'
from pathlib import Path
import pandas as pd

manifest_path = Path(
    "/home/gdx888/plants/prepared_data_cnw.csv"
)

hierarchy_path = Path(
    "/home/gdx888/Speciale/data/cnw/cnw_hierarchy_label.csv"
)

results_dir = Path(
    "/home/gdx888/plants/analysis_results/"
    "vanilla_single/vanilla_100_epochs"
)

species_file = Path(
    "data/cnw_species_not_in_gbif.txt"
)

species = [
    line.strip()
    for line in species_file.read_text().splitlines()
    if line.strip()
]

manifest = pd.read_csv(manifest_path)
hierarchy = pd.read_csv(hierarchy_path)

keys = ["image_path", "left", "top", "right", "bottom"]

print("Total bounding boxes in manifest:", len(manifest))

print("\n===== HIERARCHY MAPPING =====")

selected_hierarchy = hierarchy[
    hierarchy["species"].isin(species)
]

print(
    selected_hierarchy[
        ["species", "scientific_label_id"]
    ].to_string(index=False)
)

manifest = manifest.merge(
    hierarchy[["scientific_label_id", "species"]]
    .drop_duplicates(),
    left_on="hierarchy_id",
    right_on="scientific_label_id",
    how="left",
    validate="many_to_one",
)

print("\n===== MANIFEST SUPPORT =====")

for name in species:
    count = manifest["species"].eq(name).sum()
    print(f"{name}: {count}")

for dataset in [
    "cnw_pad_test",
    "cnw_discard_test",
    "cnw_resize_test",
]:
    print(f"\n===== {dataset} =====")

    prediction_path = (
        results_dir
        / f"{dataset}_species_all_predictions.csv"
    )

    if not prediction_path.is_file():
        print(f"Missing file: {prediction_path}")
        continue

    predictions = pd.read_csv(prediction_path)

    coordinates = predictions["bbox"].str.extract(
        r"left=(-?\d+),\s*"
        r"top=(-?\d+),\s*"
        r"right=(-?\d+),\s*"
        r"bottom=(-?\d+)"
    )

    coordinates.columns = [
        "left", "top", "right", "bottom"
    ]

    if coordinates.isna().any().any():
        raise ValueError(
            f"Could not parse bounding boxes in {prediction_path}"
        )

    predictions[coordinates.columns] = coordinates.astype(int)

    print("Total predictions:", len(predictions))

    matched = predictions.merge(
        manifest[keys + ["species", "hierarchy_id"]],
        on=keys,
        how="left",
        validate="many_to_one",
        indicator=True,
    )

    print(
        "Matched predictions:",
        matched["_merge"].eq("both").sum()
    )

    print(
        "Unmatched predictions:",
        matched["_merge"].ne("both").sum()
    )

    for name in species:
        manifest_support = manifest["species"].eq(name).sum()

        selected = matched[
            matched["species"] == name
        ]

        prediction_support = len(selected)

        print(f"\n{name}")
        print(f"  Manifest support: {manifest_support}")
        print(f"  Prediction support: {prediction_support}")
        print(
            f"  Missing observations: "
            f"{manifest_support - prediction_support}"
        )

        if not selected.empty:
            print("  Saved ground truth labels:")
            print(
                selected["true_species"]
                .value_counts(dropna=False)
                .to_string()
            )

    print("\nAll saved ground truth labels:")
    print(
        predictions["true_species"]
        .value_counts(dropna=False)
        .to_string()
    )

print("\nFinished CNW support diagnostics.")
PY