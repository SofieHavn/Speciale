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
variant_paths = {
    "resize": run_dir / "cnw_resize_test_species_misclassifications.csv",
    "discard": run_dir / "cnw_discard_test_species_misclassifications.csv",
}
output_path = results_dir / "misclassified_beta_vulgaris_cnw.csv"

for misclassification_path in variant_paths.values():
    if not misclassification_path.is_file():
        raise FileNotFoundError(
            f"Required misclassification CSV not found: {misclassification_path}"
        )

coordinate_columns = ("left", "top", "right", "bottom")
output_rows = []

for variant, misclassification_path in variant_paths.items():
    misclassified = pd.read_csv(misclassification_path)
    required_columns = {
        "image_path",
        "bbox",
        "true_species",
        "predicted_species",
    }
    missing_columns = required_columns - set(misclassified.columns)
    if missing_columns:
        raise ValueError(
            f"{misclassification_path} is missing columns: {sorted(missing_columns)}"
        )

    beta_errors = misclassified[
        misclassified["true_species"]
        .astype("string")
        .str.strip()
        .str.casefold()
        .eq("beta vulgaris")
    ].copy()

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

    parsed_boxes = beta_errors["bbox"].map(parse_bbox)
    beta_errors = beta_errors.loc[parsed_boxes.notna()].copy()

    for column in coordinate_columns:
        beta_errors[column] = parsed_boxes.loc[beta_errors.index].map(
            lambda box, name=column: box[name]
        )

    beta_errors.insert(0, "variant", variant)
    output_rows.append(beta_errors)
    print(
        f"{variant}: found {len(beta_errors)} misclassified Beta vulgaris crop(s)"
    )

if output_rows:
    combined = pd.concat(output_rows, ignore_index=True)
else:
    combined = pd.DataFrame()

selected_columns = [
    "variant",
    "image_path",
    "bbox",
    "left",
    "top",
    "right",
    "bottom",
    "true_species",
    "predicted_species",
]
selected_columns = [column for column in selected_columns if column in combined]
combined[selected_columns].to_csv(output_path, index=False)

print(f"Saved misclassified Beta vulgaris crops to: {output_path}")
print(f"Total matching rows: {len(combined)}")
PY