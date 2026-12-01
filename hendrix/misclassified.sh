#!/bin/bash
#SBATCH --job-name=openplant_confusion
#SBATCH --output=openplant_confusion_%j.out
#SBATCH --error=openplant_confusion_%j.err
#SBATCH --time=1:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G

set -euo pipefail

cd /home/gdx888/Speciale
module load python/3.10.18
source .venv/bin/activate

export XDG_CACHE_HOME=/tmp/gdx888_cache
mkdir -p /tmp/gdx888_cache
export MPLBACKEND=Agg

# Configuration
results_root=/home/gdx888/plants/analysis_results
model_name=vanilla_single
run_id=vanilla_100_epochs
dataset_key=gbif_test
domain=plants

top_n=5
rank_by=rate
min_support=1

analysis_dir="$results_root/$model_name/$run_id"
predictions_csv="$analysis_dir/${dataset_key}_species_all_predictions.csv"

output_dir="$results_root/plot_results/$domain/$model_name/$run_id"

mkdir -p "$output_dir"

if [[ ! -f "$predictions_csv" ]]; then
    echo "Missing: $predictions_csv" >&2
    exit 1
fi

export PREDICTIONS_CSV="$predictions_csv"
export OUTPUT_DIR="$output_dir"
export DATASET_KEY="$dataset_key"
export TOP_N="$top_n"
export RANK_BY="$rank_by"
export MIN_SUPPORT="$min_support"

python -u <<'PYTHON'
import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.ticker import MaxNLocator


# --------------------------------------------------
# Configuration
# --------------------------------------------------

predictions_csv = Path(os.environ["PREDICTIONS_CSV"])
output_dir = Path(os.environ["OUTPUT_DIR"])
dataset_key = os.environ["DATASET_KEY"]

top_n = int(os.environ["TOP_N"])
rank_by = os.environ["RANK_BY"]
min_support = int(os.environ["MIN_SUPPORT"])

if rank_by not in {"rate", "count"}:
    raise ValueError("rank_by must be 'rate' or 'count'")

if top_n < 1 or min_support < 1:
    raise ValueError("top_n and min_support must be positive")

prefix = f"{dataset_key}_species_openplant_confusion"


# --------------------------------------------------
# Load predictions
# --------------------------------------------------

print(f"Loading predictions from: {predictions_csv}")

predictions = pd.read_csv(predictions_csv)

required_columns = {
    "true_class_id",
    "predicted_class_id",
    "true_species",
    "predicted_species",
}

missing_columns = required_columns - set(predictions.columns)

if missing_columns:
    raise ValueError(f"Missing columns: {missing_columns}")

if predictions.empty:
    raise ValueError("Predictions CSV is empty")

for column in ["true_class_id", "predicted_class_id"]:
    values = pd.to_numeric(predictions[column], errors="raise")

    if values.isna().any() or (values % 1 != 0).any():
        raise ValueError(f"Invalid class IDs in {column}")

    predictions[column] = values.astype(int)

print(f"Number of samples: {len(predictions)}")


# --------------------------------------------------
# Build class mapping
# --------------------------------------------------

class_ids = sorted(
    set(predictions["true_class_id"])
    | set(predictions["predicted_class_id"])
)

n_classes = len(class_ids)

id_to_index = {
    class_id: index
    for index, class_id in enumerate(class_ids)
}

id_to_name = {}

for id_column, name_column in [
    ("true_class_id", "true_species"),
    ("predicted_class_id", "predicted_species"),
]:
    mapping = (
        predictions[[id_column, name_column]]
        .dropna()
        .drop_duplicates(id_column)
        .set_index(id_column)[name_column]
        .to_dict()
    )

    id_to_name.update(mapping)

print(f"Number of classes: {n_classes}")


# --------------------------------------------------
# Build full confusion matrix
# --------------------------------------------------

true_indices = (
    predictions["true_class_id"]
    .map(id_to_index)
    .to_numpy(dtype=int)
)

predicted_indices = (
    predictions["predicted_class_id"]
    .map(id_to_index)
    .to_numpy(dtype=int)
)

counts = np.zeros(
    (n_classes, n_classes),
    dtype=np.int64,
)

np.add.at(
    counts,
    (true_indices, predicted_indices),
    1,
)

support = counts.sum(axis=1)

assert counts.sum() == len(predictions)


# --------------------------------------------------
# Row-normalize confusion matrix
# --------------------------------------------------

normalized = np.divide(
    counts,
    support[:, None],
    out=np.zeros_like(counts, dtype=float),
    where=support[:, None] > 0,
)

accuracy = np.trace(counts) / counts.sum()

print(f"Overall accuracy: {accuracy:.4%}")


# --------------------------------------------------
# Find top N worst off-diagonal confusions
# --------------------------------------------------

if rank_by == "rate":
    ranking = normalized.copy()
else:
    ranking = counts.astype(float)

# Exclude correct predictions
np.fill_diagonal(ranking, 0)

# Exclude classes below minimum support
ranking[support < min_support, :] = 0

# Only consider actual misclassifications
rows, cols = np.where(ranking > 0)

ranked_pairs = sorted(
    zip(rows, cols),
    key=lambda pair: (
        -ranking[pair[0], pair[1]],
        -counts[pair[0], pair[1]],
        pair[0],
        pair[1],
    ),
)[:top_n]

top_confusions = []

for rank, (i, j) in enumerate(ranked_pairs, start=1):

    true_id = class_ids[i]
    predicted_id = class_ids[j]

    top_confusions.append({
        "rank": rank,
        "true_matrix_index": i,
        "predicted_matrix_index": j,
        "true_class_id": true_id,
        "predicted_class_id": predicted_id,
        "true_species": id_to_name.get(true_id, str(true_id)),
        "predicted_species": id_to_name.get(
            predicted_id,
            str(predicted_id),
        ),
        "count": int(counts[i, j]),
        "support": int(support[i]),
        "confusion_rate": float(normalized[i, j]),
    })

top_df = pd.DataFrame(
    top_confusions,
    columns=[
        "rank",
        "true_matrix_index",
        "predicted_matrix_index",
        "true_class_id",
        "predicted_class_id",
        "true_species",
        "predicted_species",
        "count",
        "support",
        "confusion_rate",
    ],
)

print("\nTop worst confusions:")
print(top_df.to_string(index=False))


# --------------------------------------------------
# Create OpenPlant-style confusion matrix
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(11, 10))

image = ax.imshow(
    normalized,
    cmap="viridis",
    vmin=0,
    vmax=1,
    interpolation="nearest",
    aspect="equal",
    origin="upper",
)

ax.set_xlabel("Predicted class index", fontsize=13)
ax.set_ylabel("True class index", fontsize=13)

ax.set_title(
    "Species-level confusion matrix",
    fontsize=15,
    pad=15,
)

ax.xaxis.set_major_locator(
    MaxNLocator(nbins=8, integer=True)
)

ax.yaxis.set_major_locator(
    MaxNLocator(nbins=8, integer=True)
)

ax.tick_params(axis="both", labelsize=10)

ax.set_xlim(-0.5, n_classes - 0.5)
ax.set_ylim(n_classes - 0.5, -0.5)


# --------------------------------------------------
# Highlight top confusions
# --------------------------------------------------

circle_radius = max(0.65, n_classes * 0.012)

for rank, (i, j) in enumerate(ranked_pairs, start=1):

    circle = Circle(
        (j, i),
        radius=circle_radius,
        fill=False,
        edgecolor="cyan",
        linewidth=1.5,
        zorder=5,
    )

    ax.add_patch(circle)

    ax.annotate(
        str(rank),
        xy=(j, i),
        xytext=(12, 12),
        textcoords="offset points",
        fontsize=10,
        fontweight="bold",
        color="black",
        ha="center",
        va="center",
        bbox=dict(
            boxstyle="circle,pad=0.25",
            facecolor="cyan",
            edgecolor="none",
        ),
        arrowprops=dict(
            arrowstyle="-",
            color="cyan",
            linewidth=1,
            shrinkB=7,
        ),
        zorder=6,
    )


# --------------------------------------------------
# Colorbar
# --------------------------------------------------

colorbar = fig.colorbar(
    image,
    ax=ax,
    fraction=0.046,
    pad=0.04,
)

colorbar.set_label(
    "Normalized confusion rate",
    fontsize=12,
)

colorbar.set_ticks(
    [0, 0.25, 0.50, 0.75, 1.0]
)

fig.tight_layout()


# --------------------------------------------------
# Save figures
# --------------------------------------------------

png_path = output_dir / f"{prefix}.png"
pdf_path = output_dir / f"{prefix}.pdf"

fig.savefig(
    png_path,
    dpi=400,
    bbox_inches="tight",
)

fig.savefig(
    pdf_path,
    bbox_inches="tight",
)

plt.close(fig)


# --------------------------------------------------
# Save top confusions
# --------------------------------------------------

top_csv_path = output_dir / f"{prefix}_top_confusions.csv"

top_df.to_csv(
    top_csv_path,
    index=False,
)


# --------------------------------------------------
# Save class index mapping
# --------------------------------------------------

class_mapping = pd.DataFrame({
    "matrix_index": np.arange(n_classes),
    "class_id": class_ids,
    "species": [
        id_to_name.get(class_id, str(class_id))
        for class_id in class_ids
    ],
    "support": support,
})

mapping_path = output_dir / f"{prefix}_class_index.csv"

class_mapping.to_csv(
    mapping_path,
    index=False,
)


# --------------------------------------------------
# Finished
# --------------------------------------------------

print("\nSaved:")
print(png_path)
print(pdf_path)
print(top_csv_path)
print(mapping_path)

print("\nDone.")

PYTHON