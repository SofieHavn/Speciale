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

keys = [
    "image_path",
    "left",
    "top",
    "right",
    "bottom",
]

print("Total bounding boxes in manifest:", len(manifest))

# --------------------------------------------------
# Inspect hierarchy mapping
# --------------------------------------------------

print("\n===== HIERARCHY MAPPING =====")

selected_hierarchy = hierarchy[
    hierarchy["species"].isin(species)
]

print(
    selected_hierarchy[
        ["species", "scientific_label_id"]
    ].to_string(index=False)
)

hierarchy_lookup = hierarchy[
    ["scientific_label_id", "species"]
].drop_duplicates()

manifest = manifest.merge(
    hierarchy_lookup,
    left_on="hierarchy_id",
    right_on="scientific_label_id",
    how="left",
    validate="many_to_one",
)

# --------------------------------------------------
# Remove duplicate manifest rows
# --------------------------------------------------

print("\n===== MANIFEST DUPLICATES =====")

manifest_lookup = manifest[
    keys + ["species", "hierarchy_id"]
].drop_duplicates()

print("Original manifest rows:", len(manifest))
print("Unique manifest rows:", len(manifest_lookup))

print(
    "Duplicate manifest rows removed:",
    len(manifest) - len(manifest_lookup)
)

if manifest_lookup.duplicated(keys).any():

    conflicts = manifest_lookup[
        manifest_lookup.duplicated(keys, keep=False)
    ]

    print("\nConflicting bounding box labels:")

    print(
        conflicts.head(30).to_string(index=False)
    )

    raise ValueError(
        "Same bounding box has conflicting labels."
    )

# --------------------------------------------------
# Inspect original species support
# --------------------------------------------------

print("\n===== MANIFEST SUPPORT =====")

for name in species:

    original_count = manifest["species"].eq(name).sum()

    unique_count = manifest_lookup["species"].eq(name).sum()

    print(f"\n{name}")
    print(f"  Original manifest support: {original_count}")
    print(f"  Unique bounding boxes: {unique_count}")

# --------------------------------------------------
# Compare manifest with saved predictions
# --------------------------------------------------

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
        "left",
        "top",
        "right",
        "bottom",
    ]

    if coordinates.isna().any().any():

        invalid = predictions.loc[
            coordinates.isna().any(axis=1),
            ["image_path", "bbox"],
        ]

        print(invalid.head(20).to_string(index=False))

        raise ValueError(
            f"Could not parse bounding boxes in {prediction_path}"
        )

    predictions[coordinates.columns] = coordinates.astype(int)

    print("Total predictions:", len(predictions))

    matched = predictions.merge(
        manifest_lookup,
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

    print(
        "Predictions without original species label:",
        matched["species"].isna().sum()
    )

    # ----------------------------------------------
    # Inspect the three selected unseen species
    # ----------------------------------------------

    print("\n===== SELECTED SPECIES SUPPORT =====")

    for name in species:

        original_support = manifest[
            manifest["species"] == name
        ]

        unique_support = manifest_lookup[
            manifest_lookup["species"] == name
        ]

        selected = matched[
            matched["species"] == name
        ]

        matched_unique = selected[
            keys
        ].drop_duplicates()

        print(f"\n{name}")

        print(
            "  Original manifest support:",
            len(original_support)
        )

        print(
            "  Unique manifest bounding boxes:",
            len(unique_support)
        )

        print(
            "  Prediction support:",
            len(selected)
        )

        print(
            "  Unique matched bounding boxes:",
            len(matched_unique)
        )

        print(
            "  Missing bounding boxes:",
            len(unique_support) - len(matched_unique)
        )

        if not selected.empty:

            print("  Saved ground truth labels:")

            print(
                selected["true_species"]
                .value_counts(dropna=False)
                .to_string()
            )

        else:

            print(
                "  No predictions found for this species."
            )

    # ----------------------------------------------
    # Inspect all original and saved species labels
    # ----------------------------------------------

    print("\n===== ALL RECONSTRUCTED SPECIES =====")

    print(
        matched["species"]
        .value_counts(dropna=False)
        .to_string()
    )

    print("\n===== ALL SAVED GROUND TRUTH LABELS =====")

    print(
        predictions["true_species"]
        .value_counts(dropna=False)
        .to_string()
    )

print("\nFinished CNW support diagnostics.")
PY