#!/bin/bash
#SBATCH --job-name=beta_cnw_matches
#SBATCH --output=beta_cnw_matches_%j.out
#SBATCH --error=beta_cnw_matches_%j.err
#SBATCH --time=00:20:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G

set -euo pipefail

cd /home/gdx888/Speciale
module load python/3.10.18
source .venv/bin/activate

python -u - <<'PY'
from pathlib import Path
import re

import pandas as pd


results_dir = Path("/home/gdx888/plants/analysis_results")
run_dir = results_dir / "vanilla_single" / "vanilla_100_epochs"
beta_path = results_dir / "beta_vulgaris_lifestage_examples.csv"
variant_paths = {
    "resize": run_dir / "cnw_resize_test_species_misclassifications.csv",
    "discard": run_dir / "cnw_discard_test_species_misclassifications.csv",
}
output_path = results_dir / "beta_vulgaris_cnw_matches_with_source_labels.csv"

for input_path in (beta_path, *variant_paths.values()):
    if not input_path.is_file():
        raise FileNotFoundError(f"Required input CSV not found: {input_path}")

beta = pd.read_csv(beta_path).reset_index(names="beta_row_index")
required_beta_columns = {
    "image_path",
    "stage",
    "bbox_number",
    "left",
    "top",
    "right",
    "bottom",
}
missing_beta_columns = required_beta_columns - set(beta.columns)
if missing_beta_columns:
    raise ValueError(f"Beta CSV is missing columns: {sorted(missing_beta_columns)}")

beta["_image_key"] = beta["image_path"].map(
    lambda value: Path(str(value)).name.casefold()
)
coordinate_columns = ("left", "top", "right", "bottom")
for column in coordinate_columns:
    beta[f"_{column}"] = pd.to_numeric(beta[column], errors="raise").astype(int)

output_rows = []
for variant, misclassification_path in variant_paths.items():
    errors = pd.read_csv(misclassification_path)
    required_error_columns = {"image_path", "bbox", "true_species", "predicted_species"}
    missing_error_columns = required_error_columns - set(errors.columns)
    if missing_error_columns:
        raise ValueError(
            f"{misclassification_path} is missing columns: "
            f"{sorted(missing_error_columns)}"
        )

    def parse_bbox(value):
        matches = {
            key: int(number)
            for key, number in re.findall(
                r"(left|top|right|bottom)=(-?\d+)", str(value)
            )
        }
        if set(matches) != set(coordinate_columns):
            return None
        return matches

    errors = errors.copy()
    parsed_boxes = errors["bbox"].map(parse_bbox)
    errors = errors.loc[parsed_boxes.notna()].copy()
    parsed_boxes = parsed_boxes.loc[parsed_boxes.notna()]
    for column in coordinate_columns:
        errors[f"_{column}"] = parsed_boxes.map(lambda box: box[column])
    errors["_image_key"] = errors["image_path"].map(
        lambda value: Path(str(value)).name.casefold()
    )

    matches = beta.merge(
        errors,
        on=["_image_key", *(f"_{column}" for column in coordinate_columns)],
        how="inner",
        suffixes=("_beta", "_model"),
    )
    matches["variant"] = variant
    output_rows.append(matches)
    print(
        f"{variant}: {len(matches)} Beta crop(s) matched "
        f"against {len(errors)} misclassified test crop(s)."
    )

if output_rows:
    combined = pd.concat(output_rows, ignore_index=True)
else:
    combined = pd.DataFrame()

if not combined.empty:
    combined = combined.rename(
        columns={
            "image_path_beta": "image_path",
            "true_species": "model_recorded_true_species",
        }
    )
    combined["true_species"] = "Beta vulgaris"
    selected_columns = [
        "beta_row_index",
        "variant",
        "stage",
        "image_path",
        "bbox_number",
        "left",
        "top",
        "right",
        "bottom",
        "true_species",
        "model_recorded_true_species",
        "predicted_species",
    ]
    selected_columns = [column for column in selected_columns if column in combined]
    combined[selected_columns].to_csv(output_path, index=False)
else:
    pd.DataFrame(
        columns=[
            "beta_row_index",
            "variant",
            "stage",
            "image_path",
            "bbox_number",
            *coordinate_columns,
            "true_species",
            "model_recorded_true_species",
            "predicted_species",
        ]
    ).to_csv(output_path, index=False)

print(f"Saved matches to: {output_path}")
print(f"Total matching rows: {len(combined)}")
PY