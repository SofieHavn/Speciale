#!/bin/bash
#SBATCH --job-name=openplant_confusion_v2
#SBATCH --output=openplant_confusion_v2_%j.out
#SBATCH --error=openplant_confusion_v2_%j.err
#SBATCH --time=1:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G

set -euo pipefail

cd /home/gdx888/Speciale

module load python/3.10.18
source .venv/bin/activate

export XDG_CACHE_HOME=/tmp/gdx888_cache
mkdir -p "$XDG_CACHE_HOME"
export MPLBACKEND=Agg

results_root=/home/gdx888/plants/analysis_results
model_name=vanilla_single
run_id=vanilla_100_epochs
dataset_key=gbif_test

analysis_dir="$results_root/$model_name/$run_id"
predictions="$analysis_dir/${dataset_key}_species_all_predictions.csv"

output_dir="$results_root/plot_results/plants/$model_name/$run_id"

mkdir -p "$output_dir"

python -u - "$predictions" "$output_dir" "$dataset_key" <<'PY'

import sys
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.patches import Circle
from matplotlib.ticker import MaxNLocator
from PIL import Image
from torchvision import transforms


# ============================================================
# Configuration
# ============================================================

source, output, dataset = sys.argv[1:]

output = Path(output)

TOP_N = 5
MIN_SUPPORT = 1

CMAP = "viridis"
HIGHLIGHT_COLOR = "cyan"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
})


# ============================================================
# Model image transformation
# ============================================================

# Same spatial transformation as ValidationTransform.
# ToTensor and Normalize are unnecessary for displaying
# the image with natural RGB colours.

image_transform = transforms.Compose([
    transforms.Resize(224),
    transforms.CenterCrop(224),
])


def load_model_image(row):

    image_path = Path(str(row["image_path"]))

    with Image.open(image_path) as image:

        image = image.convert("RGB")

        bbox = row.get("bbox")

        # Apply the saved bounding box before resizing.
        if isinstance(bbox, str) and bbox.startswith("Bbox("):

            coordinates = {
                key: int(value)
                for key, value in re.findall(
                    r"(left|top|right|bottom)=(-?\d+)",
                    bbox,
                )
            }

            required = {
                "left", "top", "right", "bottom"
            }

            if set(coordinates) != required:
                raise ValueError(f"Invalid bbox: {bbox}")

            image = image.crop((
                coordinates["left"],
                coordinates["top"],
                coordinates["right"],
                coordinates["bottom"],
            ))

        elif pd.notna(bbox) and str(bbox).strip():
            raise ValueError(
                f"Unsupported bbox format: {bbox}"
            )

        return image_transform(image)


# ============================================================
# Load predictions
# ============================================================

df = pd.read_csv(source)

required_columns = {
    "true_class_id",
    "predicted_class_id",
    "true_species",
    "predicted_species",
    "image_path",
}

missing = required_columns - set(df.columns)

if missing:
    raise ValueError(f"Missing columns: {missing}")

if df.empty:
    raise ValueError("Predictions CSV is empty")

for column in ["true_class_id", "predicted_class_id"]:

    values = pd.to_numeric(df[column], errors="raise")

    if not np.isfinite(values).all() or not (values % 1 == 0).all():
        raise ValueError(f"Invalid class IDs: {column}")

    df[column] = values.astype("int64")


# ============================================================
# Class IDs and species names
# ============================================================

names = {}

for prefix in ["true", "predicted"]:

    names.update(
        df.dropna(subset=[f"{prefix}_species"])
        .set_index(f"{prefix}_class_id")
        [f"{prefix}_species"]
        .to_dict()
    )

ids = np.union1d(
    df["true_class_id"],
    df["predicted_class_id"],
)

n_classes = len(ids)

true_indices = np.searchsorted(
    ids,
    df["true_class_id"],
)

predicted_indices = np.searchsorted(
    ids,
    df["predicted_class_id"],
)


# ============================================================
# Row-normalized confusion matrix
# ============================================================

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

rates = np.divide(
    counts,
    support[:, None],
    out=np.zeros_like(counts, dtype=float),
    where=support[:, None] > 0,
)


# ============================================================
# Top 5 most confused species
# ============================================================

rows, cols = np.nonzero(counts)

keep = (
    (rows != cols)
    & (support[rows] >= MIN_SUPPORT)
)

rows = rows[keep]
cols = cols[keep]

pairs = pd.DataFrame({
    "true_index": rows,
    "predicted_index": cols,
    "true_class_id": ids[rows],
    "predicted_class_id": ids[cols],
    "count": counts[rows, cols],
    "support": support[rows],
    "rate": rates[rows, cols],
})

pairs["true_species"] = (
    pairs["true_class_id"].map(names)
)

pairs["predicted_species"] = (
    pairs["predicted_class_id"].map(names)
)

top = (
    pairs.sort_values(
        [
            "rate",
            "count",
            "true_class_id",
            "predicted_class_id",
        ],
        ascending=[False, False, True, True],
    )
    .head(TOP_N)
    .copy()
)

top.insert(
    0,
    "rank",
    range(1, len(top) + 1),
)

if top.empty:
    raise ValueError("No confusion pairs found")


# ============================================================
# Figure layout
# ============================================================

fig = plt.figure(
    figsize=(18, 12),
    facecolor="white",
)

outer_grid = fig.add_gridspec(
    1,
    2,
    width_ratios=[1.15, 1],
    left=0.055,
    right=0.98,
    bottom=0.06,
    top=0.93,
    wspace=0.15,
)


# ============================================================
# Left panel: confusion matrix
# ============================================================

matrix_grid = outer_grid[0].subgridspec(
    1,
    2,
    width_ratios=[1, 0.035],
    wspace=0.04,
)

ax = fig.add_subplot(matrix_grid[0])
cax = fig.add_subplot(matrix_grid[1])

im = ax.imshow(
    rates,
    cmap=CMAP,
    vmin=0,
    vmax=1,
    interpolation="nearest",
    aspect="equal",
    origin="upper",
)

ax.set_xlabel("Predicted class index")
ax.set_ylabel("True class index")

ax.set_title(
    "Species confusion matrix",
    fontweight="bold",
    pad=15,
)

ax.xaxis.set_major_locator(
    MaxNLocator(nbins=7, integer=True)
)

ax.yaxis.set_major_locator(
    MaxNLocator(nbins=7, integer=True)
)

colorbar = fig.colorbar(
    im,
    cax=cax,
)

colorbar.set_label(
    "Fraction of true-class samples"
)

# Match the colorbar height to the square matrix.
fig.canvas.draw()

matrix_position = ax.get_position()
colorbar_position = cax.get_position()

cax.set_position([
    colorbar_position.x0,
    matrix_position.y0,
    colorbar_position.width,
    matrix_position.height,
])


# ============================================================
# Circle annotations
# ============================================================

# A matrix cell is 1 x 1.
# Its circumcircle has radius sqrt(2) / 2.

circle_radius = np.sqrt(2) / 2

for row in top.itertuples():

    x = row.predicted_index
    y = row.true_index

    circle = Circle(
        (x, y),
        radius=circle_radius,
        fill=False,
        edgecolor=HIGHLIGHT_COLOR,
        linewidth=0.8,
        zorder=5,
        clip_on=False,
    )

    ax.add_patch(circle)

    dx = 13 if x < n_classes / 2 else -13
    dy = 13 if y > n_classes / 2 else -13

    ax.annotate(
        str(row.rank),
        xy=(x, y),
        xytext=(dx, dy),
        textcoords="offset points",
        ha="center",
        va="center",
        fontsize=10,
        fontweight="bold",
        color="black",
        bbox={
            "boxstyle": "circle,pad=0.25",
            "facecolor": HIGHLIGHT_COLOR,
            "edgecolor": "none",
        },
        arrowprops={
            "arrowstyle": "-",
            "color": HIGHLIGHT_COLOR,
            "linewidth": 0.8,
        },
        zorder=6,
    )


# ============================================================
# Right panel: compact image examples
# ============================================================

example_grid = outer_grid[1].subgridspec(
    len(top),
    3,
    width_ratios=[0.35, 1, 1],
    wspace=0.04,
    hspace=0.20,
)

correct = df.loc[
    df["true_class_id"] == df["predicted_class_id"]
]

first_left_ax = None
first_right_ax = None


def show_example(axis, candidates):

    axis.axis("off")

    for _, candidate in candidates.iterrows():

        try:
            image = load_model_image(candidate)

            axis.imshow(
                image,
                interpolation="nearest",
            )

            return

        except (OSError, ValueError, TypeError) as error:

            print(
                f"Could not load "
                f"{candidate['image_path']}: {error}"
            )

    axis.text(
        0.5,
        0.5,
        "No example available",
        ha="center",
        va="center",
        transform=axis.transAxes,
        fontsize=9,
    )


for i, row in enumerate(top.itertuples()):

    text_ax = fig.add_subplot(example_grid[i, 0])
    left_ax = fig.add_subplot(example_grid[i, 1])
    right_ax = fig.add_subplot(example_grid[i, 2])

    if i == 0:
        first_left_ax = left_ax
        first_right_ax = right_ax

    # Select an actual misclassified sample
    # belonging to this specific confusion pair.

    mistakes = df.loc[
        (df["true_class_id"] == row.true_class_id)
        & (
            df["predicted_class_id"]
            == row.predicted_class_id
        )
    ]

    # Correctly classified example of predicted species.

    references = correct.loc[
        correct["true_class_id"]
        == row.predicted_class_id
    ]

    show_example(left_ax, mistakes)
    show_example(right_ax, references)

    # Species labels.

    left_ax.set_title(
        row.true_species,
        fontsize=10,
        fontstyle="italic",
        pad=4,
    )

    right_ax.set_title(
        row.predicted_species,
        fontsize=10,
        fontstyle="italic",
        pad=4,
    )

    # Rank and confusion fraction.

    text_ax.axis("off")

    text_ax.text(
        0.5,
        0.73,
        str(row.rank),
        ha="center",
        va="center",
        fontsize=12,
        fontweight="bold",
        bbox={
            "boxstyle": "circle,pad=0.3",
            "facecolor": HIGHLIGHT_COLOR,
            "edgecolor": "none",
        },
        transform=text_ax.transAxes,
    )

    text_ax.text(
        0.5,
        0.42,
        f"{row.count}/{row.support}",
        ha="center",
        va="center",
        fontsize=11,
        fontweight="bold",
        transform=text_ax.transAxes,
    )

    text_ax.text(
        0.5,
        0.23,
        f"({row.rate:.1%})",
        ha="center",
        va="center",
        fontsize=10,
        transform=text_ax.transAxes,
    )


# ============================================================
# Image panel headings
# ============================================================

fig.canvas.draw()

left_pos = first_left_ax.get_position()
right_pos = first_right_ax.get_position()

panel_center = (
    left_pos.x0 + right_pos.x1
) / 2

fig.text(
    panel_center,
    0.985,
    "Top 5 most confused species",
    ha="center",
    va="top",
    fontsize=15,
    fontweight="bold",
)

fig.text(
    (left_pos.x0 + left_pos.x1) / 2,
    0.955,
    "True species",
    ha="center",
    fontsize=11,
    fontweight="bold",
)

fig.text(
    (right_pos.x0 + right_pos.x1) / 2,
    0.955,
    "Predicted species",
    ha="center",
    fontsize=11,
    fontweight="bold",
)


# ============================================================
# Save results
# ============================================================

prefix = (
    output
    / f"{dataset}_species_openplant_confusion_v2"
)

top.to_csv(
    f"{prefix}_top_confusions.csv",
    index=False,
)

pd.DataFrame({
    "matrix_index": np.arange(n_classes),
    "class_id": ids,
    "class_name": [
        names.get(i, str(i)) for i in ids
    ],
    "support": support,
}).to_csv(
    f"{prefix}_class_index.csv",
    index=False,
)

for extension in ["png", "pdf"]:

    fig.savefig(
        f"{prefix}.{extension}",
        dpi=350,
        bbox_inches="tight",
        pad_inches=0.05,
        facecolor="white",
    )

plt.close(fig)

print("\nTop 5 most confused species:\n")

print(
    top[
        [
            "rank",
            "true_species",
            "predicted_species",
            "count",
            "support",
            "rate",
        ]
    ].to_string(index=False)
)

print(f"\nTotal samples: {len(df)}")
print(f"Number of classes: {n_classes}")
print(f"Accuracy: {np.trace(counts) / len(df):.2%}")
print(f"\nSaved outputs: {prefix}*")

PY