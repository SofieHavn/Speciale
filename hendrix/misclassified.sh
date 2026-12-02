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

# --------------------------------------------------
# Configuration
# --------------------------------------------------

results_root=/home/gdx888/plants/analysis_results
model_name=vanilla_single
run_id=vanilla_100_epochs
dataset_key=gbif_test
domain=plants

top_n=5
rank_by=rate
min_support=1

analysis_dir="$results_root/$model_name/$run_id"
output_dir="$results_root/plot_results/$domain/$model_name/$run_id"

mkdir -p "$output_dir"

required_files=(
    "${dataset_key}_species_all_predictions.csv"
    "${dataset_key}_species_misclassifications.csv"
    "${dataset_key}_species_correct_examples.csv"
)

for filename in "${required_files[@]}"; do
    if [[ ! -f "$analysis_dir/$filename" ]]; then
        echo "Missing: $analysis_dir/$filename" >&2
        exit 1
    fi
done

export ANALYSIS_DIR="$analysis_dir"
export OUTPUT_DIR="$output_dir"
export DATASET_KEY="$dataset_key"
export TOP_N="$top_n"
export RANK_BY="$rank_by"
export MIN_SUPPORT="$min_support"

python -u <<'PYTHON'
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe

from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.ticker import MaxNLocator, PercentFormatter
from PIL import Image, ImageOps


# --------------------------------------------------
# Configuration
# --------------------------------------------------

analysis_dir = Path(os.environ["ANALYSIS_DIR"])
output_dir = Path(os.environ["OUTPUT_DIR"])
dataset_key = os.environ["DATASET_KEY"]

top_n = int(os.environ["TOP_N"])
rank_by = os.environ["RANK_BY"]
min_support = int(os.environ["MIN_SUPPORT"])

if rank_by not in {"rate", "count"}:
    raise ValueError("rank_by must be rate or count")

if top_n < 1 or min_support < 1:
    raise ValueError("top_n and min_support must be positive")

prefix = f"{dataset_key}_species_openplant_confusion_red_green"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})


# --------------------------------------------------
# Load data
# --------------------------------------------------

predictions = pd.read_csv(
    analysis_dir / f"{dataset_key}_species_all_predictions.csv"
)

mistakes = pd.read_csv(
    analysis_dir / f"{dataset_key}_species_misclassifications.csv"
)

correct_examples = pd.read_csv(
    analysis_dir / f"{dataset_key}_species_correct_examples.csv"
)

required = {
    "true_class_id",
    "predicted_class_id",
    "true_species",
    "predicted_species",
}

missing = required - set(predictions.columns)

if missing:
    raise ValueError(f"Missing prediction columns: {missing}")

if predictions.empty:
    raise ValueError("Predictions CSV is empty")

for column in ["true_class_id", "predicted_class_id"]:
    values = pd.to_numeric(
        predictions[column],
        errors="raise",
    )

    if values.isna().any() or (values % 1 != 0).any():
        raise ValueError(f"Invalid IDs in {column}")

    predictions[column] = values.astype(int)

print(f"Predictions: {len(predictions)}")
print(f"Misclassifications: {len(mistakes)}")
print(f"Correct examples: {len(correct_examples)}")


# --------------------------------------------------
# Class mapping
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

print(f"Classes: {n_classes}")


# --------------------------------------------------
# Build confusion matrix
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
# Row normalization
# --------------------------------------------------

normalized = np.divide(
    counts,
    support[:, None],
    out=np.zeros_like(counts, dtype=float),
    where=support[:, None] > 0,
)

accuracy = np.trace(counts) / counts.sum()

print(f"Overall accuracy: {accuracy:.2%}")


# --------------------------------------------------
# Rank off-diagonal confusions
# --------------------------------------------------

ranking = (
    normalized.copy()
    if rank_by == "rate"
    else counts.astype(float)
)

# Exclude correct predictions
np.fill_diagonal(ranking, 0)

# Exclude classes below minimum support
ranking[support < min_support, :] = 0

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

for rank, (i, j) in enumerate(
    ranked_pairs,
    start=1,
):

    true_id = class_ids[i]
    predicted_id = class_ids[j]

    top_confusions.append({
        "rank": rank,
        "true_matrix_index": i,
        "predicted_matrix_index": j,
        "true_class_id": true_id,
        "predicted_class_id": predicted_id,
        "true_species": id_to_name.get(
            true_id,
            str(true_id),
        ),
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

print("\nTop confusions:")
print(top_df.to_string(index=False))


# --------------------------------------------------
# Image loading with bounding box support
# --------------------------------------------------

def load_image(row):

    image_path = row.get("image_path")

    if pd.isna(image_path):
        return None

    image_path = Path(str(image_path))

    if not image_path.is_file():
        print(f"Image not found: {image_path}")
        return None

    try:

        with Image.open(image_path) as source:
            image = source.convert("RGB")

        bbox = row.get("bbox")

        if isinstance(bbox, str) and bbox.startswith("Bbox("):

            coordinates = {
                key: int(value)
                for key, value in re.findall(
                    r"(left|top|right|bottom)=(-?\d+)",
                    bbox,
                )
            }

            if set(coordinates) == {
                "left",
                "top",
                "right",
                "bottom",
            }:

                left = max(0, coordinates["left"])
                top = max(0, coordinates["top"])
                right = min(
                    image.width,
                    coordinates["right"],
                )
                bottom = min(
                    image.height,
                    coordinates["bottom"],
                )

                if right > left and bottom > top:

                    image = image.crop((
                        left,
                        top,
                        right,
                        bottom,
                    ))

        # Square images without white padding
        image = ImageOps.fit(
            image,
            (320, 320),
            method=Image.Resampling.LANCZOS,
            centering=(0.5, 0.5),
        )

        return image

    except (OSError, ValueError, TypeError) as error:

        print(f"Could not load {image_path}: {error}")
        return None


def first_available_image(frame):

    for _, row in frame.iterrows():

        image = load_image(row)

        if image is not None:
            return image

    return None


def show_image(ax, image):

    ax.axis("off")

    if image is not None:

        ax.imshow(image)

    else:

        ax.text(
            0.5,
            0.5,
            "No image\navailable",
            ha="center",
            va="center",
            fontsize=9,
            color="gray",
            transform=ax.transAxes,
        )


# --------------------------------------------------
# Color maps
# --------------------------------------------------

green_cmap = LinearSegmentedColormap.from_list(
    "correct_predictions",
    [
        "#FFFFFF",
        "#C7E9C0",
        "#74C476",
        "#31A354",
        "#006D2C",
    ],
)

red_cmap = LinearSegmentedColormap.from_list(
    "incorrect_predictions",
    [
        "#FFFFFF",
        "#FCBBA1",
        "#FB6A4A",
        "#DE2D26",
        "#A50F15",
    ],
)

green_cmap.set_bad((0, 0, 0, 0))
red_cmap.set_bad((0, 0, 0, 0))

norm = Normalize(
    vmin=0,
    vmax=1,
)


# --------------------------------------------------
# Separate correct and incorrect predictions
# --------------------------------------------------

diagonal_mask = np.eye(
    n_classes,
    dtype=bool,
)

correct_matrix = np.ma.masked_where(
    ~diagonal_mask,
    normalized,
)

incorrect_matrix = np.ma.masked_where(
    diagonal_mask,
    normalized,
)


# --------------------------------------------------
# Figure layout
# --------------------------------------------------

n_rows = max(len(top_df), 1)

fig = plt.figure(
    figsize=(16, max(8, n_rows * 1.65)),
    constrained_layout=False,
)

outer_grid = fig.add_gridspec(
    1,
    2,
    width_ratios=[1.15, 1],
    left=0.055,
    right=0.98,
    bottom=0.08,
    top=0.93,
    wspace=0.22,
)

left_grid = outer_grid[0].subgridspec(
    1,
    2,
    width_ratios=[1, 0.09],
    wspace=0.04,
)

ax = fig.add_subplot(left_grid[0, 0])


# --------------------------------------------------
# Panel A: Confusion matrix
# --------------------------------------------------

ax.set_facecolor("white")

# Incorrect predictions: red
ax.imshow(
    incorrect_matrix,
    cmap=red_cmap,
    norm=norm,
    interpolation="nearest",
    aspect="equal",
    origin="upper",
)

# Correct predictions: green
ax.imshow(
    correct_matrix,
    cmap=green_cmap,
    norm=norm,
    interpolation="nearest",
    aspect="equal",
    origin="upper",
)

ax.set_xlabel(
    "Predicted class index",
    fontsize=12,
)

ax.set_ylabel(
    "True class index",
    fontsize=12,
)

ax.set_title(
    "(a) Species-level confusion matrix",
    loc="left",
    fontweight="bold",
    pad=15,
)

ax.xaxis.set_major_locator(
    MaxNLocator(nbins=8, integer=True)
)

ax.yaxis.set_major_locator(
    MaxNLocator(nbins=8, integer=True)
)

ax.tick_params(
    axis="both",
    labelsize=10,
)

ax.set_xlim(
    -0.5,
    n_classes - 0.5,
)

ax.set_ylim(
    n_classes - 0.5,
    -0.5,
)

for spine in ax.spines.values():

    spine.set_color("#555555")
    spine.set_linewidth(0.7)


# --------------------------------------------------
# Highlight top confusions
# --------------------------------------------------

for rank, (i, j) in enumerate(
    ranked_pairs,
    start=1,
):

    ax.scatter(
        j,
        i,
        s=65,
        facecolors="none",
        edgecolors="black",
        linewidths=1.2,
        zorder=5,
        clip_on=False,
    )

    x_offset = (
        -12
        if j > n_classes * 0.85
        else 12
    )

    # Keep annotations inside the matrix near edges
    y_offset = (
        -12
        if i < n_classes * 0.85
        else 12
    )

    annotation = ax.annotate(
        str(rank),
        xy=(j, i),
        xytext=(x_offset, y_offset),
        textcoords="offset points",
        fontsize=10,
        fontweight="bold",
        color="black",
        ha="center",
        va="center",
        annotation_clip=False,
        arrowprops={
            "arrowstyle": "-",
            "color": "black",
            "linewidth": 0.7,
            "shrinkB": 5,
        },
        zorder=6,
    )

    annotation.set_path_effects([
        pe.withStroke(
            linewidth=2.5,
            foreground="white",
        )
    ])


# --------------------------------------------------
# Separate colorbars
# --------------------------------------------------

fig.canvas.draw()

position = ax.get_position()

bar_width = 0.012
bar_gap = 0.012
vertical_gap = 0.065

bar_height = (
    position.height - vertical_gap
) / 2

bar_x = position.x1 + bar_gap


# Green colorbar: correct predictions
green_cax = fig.add_axes([
    bar_x,
    position.y0 + bar_height + vertical_gap,
    bar_width,
    bar_height,
])

green_bar = fig.colorbar(
    ScalarMappable(
        norm=norm,
        cmap=green_cmap,
    ),
    cax=green_cax,
)

green_bar.set_label(
    "Correct predictions",
    fontsize=9,
)

green_bar.set_ticks([
    0,
    0.25,
    0.50,
    0.75,
    1,
])

green_bar.ax.yaxis.set_major_formatter(
    PercentFormatter(xmax=1)
)

green_bar.ax.tick_params(
    labelsize=8,
    length=3,
)

green_bar.outline.set_linewidth(0.5)


# Red colorbar: incorrect predictions
red_cax = fig.add_axes([
    bar_x,
    position.y0,
    bar_width,
    bar_height,
])

red_bar = fig.colorbar(
    ScalarMappable(
        norm=norm,
        cmap=red_cmap,
    ),
    cax=red_cax,
)

red_bar.set_label(
    "Incorrect predictions",
    fontsize=9,
)

red_bar.set_ticks([
    0,
    0.25,
    0.50,
    0.75,
    1,
])

red_bar.ax.yaxis.set_major_formatter(
    PercentFormatter(xmax=1)
)

red_bar.ax.tick_params(
    labelsize=8,
    length=3,
)

red_bar.outline.set_linewidth(0.5)


# --------------------------------------------------
# Panel B: Top confusion examples
# --------------------------------------------------

right_grid = outer_grid[1].subgridspec(
    n_rows + 1,
    4,
    width_ratios=[0.13, 1.25, 1.25, 0.55],
    height_ratios=[0.35] + [1] * n_rows,
    wspace=0.06,
    hspace=0.28,
)


# Panel title
header_ax = fig.add_subplot(
    right_grid[0, :]
)

header_ax.axis("off")

header_ax.set_title(
    f"(b) Top {len(top_df)} worst confusions",
    loc="left",
    fontweight="bold",
    pad=12,
)


# Column headers
true_header = fig.add_subplot(
    right_grid[0, 1]
)

true_header.axis("off")

true_header.text(
    0.5,
    0.1,
    "True species",
    ha="center",
    va="center",
    fontsize=10,
    fontweight="bold",
)

predicted_header = fig.add_subplot(
    right_grid[0, 2]
)

predicted_header.axis("off")

predicted_header.text(
    0.5,
    0.1,
    "Predicted species",
    ha="center",
    va="center",
    fontsize=10,
    fontweight="bold",
)

stats_header = fig.add_subplot(
    right_grid[0, 3]
)

stats_header.axis("off")

stats_header.text(
    0.5,
    0.1,
    "Confusion",
    ha="center",
    va="center",
    fontsize=10,
    fontweight="bold",
)


# Handle models with no misclassifications
if top_df.empty:

    empty_ax = fig.add_subplot(
        right_grid[1, :]
    )

    empty_ax.axis("off")

    empty_ax.text(
        0.5,
        0.5,
        "No eligible misclassifications",
        ha="center",
        va="center",
    )


# --------------------------------------------------
# Plot individual confusion examples
# --------------------------------------------------

for row_index, confusion in enumerate(
    top_confusions,
    start=1,
):

    rank = confusion["rank"]

    true_id = confusion["true_class_id"]
    predicted_id = confusion["predicted_class_id"]

    true_name = confusion["true_species"]
    predicted_name = confusion["predicted_species"]

    count = confusion["count"]
    class_support = confusion["support"]
    rate = confusion["confusion_rate"]

    print(
        f"\n#{rank}: "
        f"{true_name} -> {predicted_name}"
    )


    # ----------------------------------------------
    # Find actual misclassified image
    # ----------------------------------------------

    matching_mistakes = mistakes.loc[
        (mistakes["true_class_id"] == true_id)
        & (
            mistakes["predicted_class_id"]
            == predicted_id
        )
    ]

    fallback_mistakes = predictions.loc[
        (predictions["true_class_id"] == true_id)
        & (
            predictions["predicted_class_id"]
            == predicted_id
        )
    ]

    matching_mistakes = pd.concat(
        [
            matching_mistakes,
            fallback_mistakes,
        ],
        ignore_index=True,
    )


    # ----------------------------------------------
    # Find correctly classified reference image
    # ----------------------------------------------

    matching_correct = correct_examples.loc[
        correct_examples["true_class_id"]
        == predicted_id
    ]

    if "predicted_class_id" in matching_correct.columns:

        matching_correct = matching_correct.loc[
            matching_correct["predicted_class_id"]
            == predicted_id
        ]

    fallback_correct = predictions.loc[
        (
            predictions["true_class_id"]
            == predicted_id
        )
        & (
            predictions["predicted_class_id"]
            == predicted_id
        )
    ]

    matching_correct = pd.concat(
        [
            matching_correct,
            fallback_correct,
        ],
        ignore_index=True,
    )

    print(
        f"Matching mistakes: "
        f"{len(matching_mistakes)}"
    )

    print(
        f"Matching references: "
        f"{len(matching_correct)}"
    )

    true_image = first_available_image(
        matching_mistakes
    )

    predicted_image = first_available_image(
        matching_correct
    )


    # ----------------------------------------------
    # Rank marker
    # ----------------------------------------------

    rank_ax = fig.add_subplot(
        right_grid[row_index, 0]
    )

    rank_ax.axis("off")

    rank_ax.text(
        0.5,
        0.5,
        str(rank),
        ha="center",
        va="center",
        fontsize=11,
        fontweight="bold",
        bbox={
            "boxstyle": "circle,pad=0.30",
            "facecolor": "white",
            "edgecolor": "black",
            "linewidth": 1.2,
        },
    )


    # ----------------------------------------------
    # True species image
    # ----------------------------------------------

    true_ax = fig.add_subplot(
        right_grid[row_index, 1]
    )

    show_image(
        true_ax,
        true_image,
    )

    true_ax.set_title(
        true_name,
        fontsize=10,
        fontstyle="italic",
        pad=5,
    )


    # ----------------------------------------------
    # Predicted species image
    # ----------------------------------------------

    predicted_ax = fig.add_subplot(
        right_grid[row_index, 2]
    )

    show_image(
        predicted_ax,
        predicted_image,
    )

    predicted_ax.set_title(
        predicted_name,
        fontsize=10,
        fontstyle="italic",
        pad=5,
    )


    # ----------------------------------------------
    # Confusion statistics
    # ----------------------------------------------

    stats_ax = fig.add_subplot(
        right_grid[row_index, 3]
    )

    stats_ax.axis("off")

    stats_ax.text(
        0.5,
        0.60,
        f"{rate:.1%}",
        ha="center",
        va="center",
        fontsize=15,
        fontweight="bold",
        color="#A50F15",
    )

    stats_ax.text(
        0.5,
        0.39,
        f"{count}/{class_support}",
        ha="center",
        va="center",
        fontsize=10,
        color="#222222",
    )

    stats_ax.text(
        0.5,
        0.24,
        "samples",
        ha="center",
        va="center",
        fontsize=9,
        color="#777777",
    )


# --------------------------------------------------
# Save figure
# --------------------------------------------------

png_path = output_dir / f"{prefix}.png"
pdf_path = output_dir / f"{prefix}.pdf"

fig.savefig(
    png_path,
    dpi=400,
    bbox_inches="tight",
    pad_inches=0.15,
)

fig.savefig(
    pdf_path,
    dpi=300,
    bbox_inches="tight",
    pad_inches=0.15,
)

plt.close(fig)


# --------------------------------------------------
# Save confusion statistics
# --------------------------------------------------

csv_path = (
    output_dir
    / f"{prefix}_top_confusions.csv"
)

top_df.to_csv(
    csv_path,
    index=False,
)


# --------------------------------------------------
# Save class mapping
# --------------------------------------------------

class_mapping = pd.DataFrame({
    "matrix_index": np.arange(n_classes),
    "class_id": class_ids,
    "species": [
        id_to_name.get(
            class_id,
            str(class_id),
        )
        for class_id in class_ids
    ],
    "support": support,
})

mapping_path = (
    output_dir
    / f"{prefix}_class_index.csv"
)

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
print(csv_path)
print(mapping_path)

print("\nDone.")

PYTHON