#!/bin/bash
#SBATCH --job-name=openplant_scatter
#SBATCH --output=openplant_scatter_%j.out
#SBATCH --error=openplant_scatter_%j.err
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

random_seed=42
jitter=0.38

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
export RANDOM_SEED="$random_seed"
export JITTER="$jitter"


python -u <<'PYTHON'

import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import matplotlib.patheffects as pe

from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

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

random_seed = int(os.environ["RANDOM_SEED"])
jitter = float(os.environ["JITTER"])

if rank_by not in {"rate", "count"}:
    raise ValueError("rank_by must be rate or count")

if not 0 <= jitter < 0.5:
    raise ValueError("jitter must be between 0 and 0.5")

if top_n < 1 or min_support < 1:
    raise ValueError("top_n and min_support must be positive")

prefix = f"{dataset_key}_species_openplant_sample_scatter"

correct_color = "#238B45"
incorrect_color = "#D73027"

rng = np.random.default_rng(random_seed)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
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
    raise ValueError(f"Missing columns: {missing}")

if predictions.empty:
    raise ValueError("Predictions CSV is empty")

for frame in [
    predictions,
    mistakes,
    correct_examples,
]:

    for column in [
        "true_class_id",
        "predicted_class_id",
    ]:

        if column in frame.columns:

            values = pd.to_numeric(
                frame[column],
                errors="raise",
            )

            if values.isna().any() or (values % 1 != 0).any():
                raise ValueError(f"Invalid IDs in {column}")

            frame[column] = values.astype(int)

print(f"Predictions: {len(predictions)}")
print(f"Misclassifications CSV: {len(mistakes)}")
print(f"Correct examples CSV: {len(correct_examples)}")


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
# Individual sample predictions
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

is_correct = true_indices == predicted_indices

n_samples = len(predictions)
n_correct = int(is_correct.sum())
n_incorrect = int((~is_correct).sum())

accuracy = n_correct / n_samples

print(f"Total samples: {n_samples}")
print(f"Correct predictions: {n_correct}")
print(f"Incorrect predictions: {n_incorrect}")
print(f"Overall accuracy: {accuracy:.2%}")


# --------------------------------------------------
# Generate jitter
# --------------------------------------------------
#
# Each CSV row receives exactly one x-coordinate
# and one y-coordinate.
#
# Jitter prevents predictions belonging to the
# same class pair from occupying identical points.
#
# Coordinates remain inside their class cells.
# --------------------------------------------------

x_jitter = rng.uniform(
    -jitter,
    jitter,
    size=n_samples,
)

y_jitter = rng.uniform(
    -jitter,
    jitter,
    size=n_samples,
)

x = predicted_indices.astype(float) + x_jitter
y = true_indices.astype(float) + y_jitter

assert len(x) == n_samples
assert len(y) == n_samples

assert np.array_equal(
    np.floor(x + 0.5).astype(int),
    predicted_indices,
)

assert np.array_equal(
    np.floor(y + 0.5).astype(int),
    true_indices,
)


# --------------------------------------------------
# Confusion statistics
# --------------------------------------------------
#
# Used ONLY for ranking and reporting.
# The scatter plot itself uses individual samples.
# --------------------------------------------------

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

assert counts.sum() == n_samples
assert np.trace(counts) == n_correct

normalized = np.divide(
    counts,
    support[:, None],
    out=np.zeros_like(counts, dtype=float),
    where=support[:, None] > 0,
)

ranking = (
    normalized.copy()
    if rank_by == "rate"
    else counts.astype(float)
)

np.fill_diagonal(ranking, 0)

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


# --------------------------------------------------
# Top confusion pairs
# --------------------------------------------------

top_confusions = []

for rank, (i, j) in enumerate(
    ranked_pairs,
    start=1,
):

    true_id = class_ids[i]
    predicted_id = class_ids[j]

    top_confusions.append({
        "rank": rank,
        "true_matrix_index": int(i),
        "predicted_matrix_index": int(j),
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
# Image loading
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

        if isinstance(bbox, str):

            coordinates = {
                key: int(float(value))
                for key, value in re.findall(
                    r"(left|top|right|bottom)\s*=\s*"
                    r"(-?\d+(?:\.\d+)?)",
                    bbox,
                )
            }

            if set(coordinates) == {
                "left",
                "top",
                "right",
                "bottom",
            }:

                left = max(
                    0,
                    coordinates["left"],
                )

                top = max(
                    0,
                    coordinates["top"],
                )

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

        # Preserve the complete bounding box crop.
        # Do not remove additional plant features.

        image = ImageOps.contain(
            image,
            (320, 320),
            method=Image.Resampling.LANCZOS,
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
# Scatter plotting function
# --------------------------------------------------

def plot_predictions(
    ax,
    mask=None,
    point_size=1.5,
    alpha=0.55,
):

    if mask is None:

        mask = np.ones(
            n_samples,
            dtype=bool,
        )

    correct_mask = mask & is_correct
    incorrect_mask = mask & ~is_correct

    # Correct predictions first
    ax.scatter(
        x[correct_mask],
        y[correct_mask],
        s=point_size,
        c=correct_color,
        alpha=alpha,
        linewidths=0,
        rasterized=True,
        zorder=2,
    )

    # Incorrect predictions on top
    ax.scatter(
        x[incorrect_mask],
        y[incorrect_mask],
        s=point_size,
        c=incorrect_color,
        alpha=min(alpha + 0.15, 1),
        linewidths=0,
        rasterized=True,
        zorder=3,
    )

    ax.set_facecolor("#FAFAFA")

    ax.set_aspect(
        "equal",
        adjustable="box",
    )

    ax.tick_params(
        axis="both",
        labelsize=8,
        length=3,
    )

    for spine in ax.spines.values():

        spine.set_color("#555555")
        spine.set_linewidth(0.7)


# --------------------------------------------------
# Mark confusion pairs
# --------------------------------------------------

def mark_confusions(
    ax,
    x_limits=None,
    y_limits=None,
):

    for confusion in top_confusions:

        rank = confusion["rank"]

        i = confusion["true_matrix_index"]
        j = confusion["predicted_matrix_index"]

        if x_limits is not None:

            if not x_limits[0] <= j <= x_limits[1]:
                continue

        if y_limits is not None:

            if not y_limits[0] <= i <= y_limits[1]:
                continue

        # Outline the complete class-pair cell.

        rectangle = Rectangle(
            (j - 0.48, i - 0.48),
            0.96,
            0.96,
            facecolor="none",
            edgecolor="black",
            linewidth=1.0,
            zorder=5,
        )

        ax.add_patch(rectangle)

        x_offset = (
            -12
            if j > n_classes * 0.85
            else 12
        )

        annotation = ax.annotate(
            str(rank),
            xy=(j, i),
            xytext=(x_offset, -12),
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
                "shrinkB": 4,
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
# Axis ticks
# --------------------------------------------------

def set_class_ticks(
    ax,
    start,
    end,
    max_ticks=6,
):

    available = np.arange(
        start,
        end + 1,
    )

    step = max(
        1,
        int(np.ceil(len(available) / max_ticks)),
    )

    ticks = available[::step]

    labels = [
        str(class_ids[index])
        for index in ticks
    ]

    ax.set_xticks(ticks)
    ax.set_yticks(ticks)

    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)


# --------------------------------------------------
# Define four diagonal zoom regions
# --------------------------------------------------

regions = []

for indices in np.array_split(
    np.arange(n_classes),
    min(4, n_classes),
):

    if len(indices) == 0:
        continue

    regions.append((
        int(indices[0]),
        int(indices[-1]),
    ))


# --------------------------------------------------
# Figure layout
# --------------------------------------------------

n_examples = max(
    len(top_confusions),
    1,
)

fig = plt.figure(
    figsize=(
        max(15, n_examples * 3.2),
        12,
    ),
    constrained_layout=False,
)

outer_grid = fig.add_gridspec(
    2,
    2,
    width_ratios=[1.15, 1],
    height_ratios=[2.1, 1],
    left=0.065,
    right=0.975,
    bottom=0.055,
    top=0.94,
    wspace=0.20,
    hspace=0.28,
)


# --------------------------------------------------
# Panel A: Main sample-level scatter plot
# --------------------------------------------------

ax_main = fig.add_subplot(
    outer_grid[0, 0]
)

plot_predictions(
    ax_main,
    point_size=1.3,
    alpha=0.55,
)

ax_main.set_xlim(
    -0.5,
    n_classes - 0.5,
)

ax_main.set_ylim(
    n_classes - 0.5,
    -0.5,
)

set_class_ticks(
    ax_main,
    0,
    n_classes - 1,
    max_ticks=8,
)

ax_main.set_xlabel(
    "Predicted class ID",
)

ax_main.set_ylabel(
    "True class ID",
)

ax_main.set_title(
    "(a) Sample-level classification results",
    loc="left",
    fontweight="bold",
    pad=14,
)


# --------------------------------------------------
# Draw zoom regions on main plot
# --------------------------------------------------

for region_index, (start, end) in enumerate(
    regions,
):

    region_size = end - start + 1

    rectangle = Rectangle(
        (start - 0.5, start - 0.5),
        region_size,
        region_size,
        facecolor="none",
        edgecolor="#555555",
        linestyle="--",
        linewidth=0.9,
        zorder=4,
    )

    ax_main.add_patch(rectangle)

    ax_main.text(
        start - 0.2,
        start - 0.1,
        chr(97 + region_index),
        fontsize=10,
        fontweight="bold",
        color="#333333",
        ha="left",
        va="top",
        zorder=7,
        path_effects=[
            pe.withStroke(
                linewidth=2,
                foreground="white",
            )
        ],
    )

mark_confusions(ax_main)


# --------------------------------------------------
# Main plot legend
# --------------------------------------------------

legend_handles = [

    Line2D(
        [0],
        [0],
        marker="o",
        linestyle="none",
        markerfacecolor=correct_color,
        markeredgecolor="none",
        markersize=5,
        label="Correct prediction",
    ),

    Line2D(
        [0],
        [0],
        marker="o",
        linestyle="none",
        markerfacecolor=incorrect_color,
        markeredgecolor="none",
        markersize=5,
        label="Incorrect prediction",
    ),

]

ax_main.legend(
    handles=legend_handles,
    loc="upper center",
    bbox_to_anchor=(0.5, -0.12),
    ncol=2,
    frameon=False,
    fontsize=9,
)

ax_main.text(
    0.5,
    -0.21,
    (
        f"N = {n_samples:,} samples | "
        f"Accuracy = {accuracy:.2%}"
    ),
    transform=ax_main.transAxes,
    ha="center",
    va="center",
    fontsize=9,
)


# --------------------------------------------------
# Panel B: Four enlarged diagonal regions
# --------------------------------------------------

zoom_grid = outer_grid[0, 1].subgridspec(
    2,
    2,
    wspace=0.28,
    hspace=0.35,
)

for region_index, (start, end) in enumerate(
    regions,
):

    zoom_ax = fig.add_subplot(
        zoom_grid[
            region_index // 2,
            region_index % 2,
        ]
    )

    # Select only samples inside this zoom region.
    # Reuse the exact same jitter coordinates.

    region_mask = (
        (true_indices >= start)
        & (true_indices <= end)
        & (predicted_indices >= start)
        & (predicted_indices <= end)
    )

    plot_predictions(
        zoom_ax,
        mask=region_mask,
        point_size=3.0,
        alpha=0.65,
    )

    zoom_ax.set_xlim(
        start - 0.5,
        end + 0.5,
    )

    zoom_ax.set_ylim(
        end + 0.5,
        start - 0.5,
    )

    set_class_ticks(
        zoom_ax,
        start,
        end,
        max_ticks=5,
    )

    zoom_ax.set_title(
        (
            f"({chr(97 + region_index)}) "
            f"Classes {class_ids[start]}"
            f"-{class_ids[end]}"
        ),
        fontsize=10,
        fontweight="bold",
        pad=8,
    )

    zoom_ax.set_xlabel(
        "Predicted class ID",
        fontsize=8,
    )

    zoom_ax.set_ylabel(
        "True class ID",
        fontsize=8,
    )

    mark_confusions(
        zoom_ax,
        x_limits=(start, end),
        y_limits=(start, end),
    )

    print(
        f"Zoom {chr(97 + region_index)}: "
        f"{int(region_mask.sum())} predictions"
    )

fig.text(
    0.57,
    0.965,
    "(b) Enlarged diagonal regions",
    fontsize=12,
    fontweight="bold",
)


# --------------------------------------------------
# Panel C: Top confusion examples
# --------------------------------------------------

examples_grid = outer_grid[1, :].subgridspec(
    1,
    n_examples,
    wspace=0.25,
)

examples_position = outer_grid[1, :].get_position(
    fig
)

fig.text(
    examples_position.x0,
    examples_position.y1 + 0.025,
    f"(c) Top {len(top_confusions)} species confusions",
    fontsize=12,
    fontweight="bold",
)


# --------------------------------------------------
# Handle perfect classification
# --------------------------------------------------

if not top_confusions:

    empty_ax = fig.add_subplot(
        examples_grid[0, 0]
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
# Plot confusion example pairs
# --------------------------------------------------

for column_index, confusion in enumerate(
    top_confusions,
):

    rank = confusion["rank"]

    true_id = confusion["true_class_id"]
    predicted_id = confusion["predicted_class_id"]

    true_name = confusion["true_species"]
    predicted_name = confusion["predicted_species"]

    count = confusion["count"]
    class_support = confusion["support"]
    rate = confusion["confusion_rate"]


    # ----------------------------------------------
    # Find misclassified sample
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
    # Find correctly classified reference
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

    true_image = first_available_image(
        matching_mistakes
    )

    predicted_image = first_available_image(
        matching_correct
    )

    print(
        f"Example {rank}: "
        f"{true_name} -> {predicted_name}"
    )


    # ----------------------------------------------
    # Layout for individual pair
    # ----------------------------------------------

    pair_grid = examples_grid[
        0,
        column_index,
    ].subgridspec(
        3,
        2,
        height_ratios=[0.25, 1, 0.45],
        wspace=0.10,
        hspace=0.15,
    )


    # ----------------------------------------------
    # Rank and confusion rate
    # ----------------------------------------------

    header_ax = fig.add_subplot(
        pair_grid[0, :]
    )

    header_ax.axis("off")

    header_ax.text(
        0.5,
        0.5,
        f"#{rank}  |  {rate:.1%}",
        ha="center",
        va="center",
        fontsize=12,
        fontweight="bold",
        color="#A50F15",
    )


    # ----------------------------------------------
    # True species image
    # ----------------------------------------------

    true_ax = fig.add_subplot(
        pair_grid[1, 0]
    )

    show_image(
        true_ax,
        true_image,
    )

    true_ax.set_title(
        "True sample",
        fontsize=8,
        pad=5,
    )


    # ----------------------------------------------
    # Predicted species reference image
    # ----------------------------------------------

    predicted_ax = fig.add_subplot(
        pair_grid[1, 1]
    )

    show_image(
        predicted_ax,
        predicted_image,
    )

    predicted_ax.set_title(
        "Predicted reference",
        fontsize=8,
        pad=5,
    )


    # ----------------------------------------------
    # Species labels and statistics
    # ----------------------------------------------

    label_ax = fig.add_subplot(
        pair_grid[2, :]
    )

    label_ax.axis("off")

    label_ax.text(
        0.5,
        0.85,
        true_name,
        ha="center",
        va="center",
        fontsize=9,
        fontstyle="italic",
    )

    label_ax.text(
        0.5,
        0.60,
        "↓",
        ha="center",
        va="center",
        fontsize=10,
    )

    label_ax.text(
        0.5,
        0.35,
        predicted_name,
        ha="center",
        va="center",
        fontsize=9,
        fontstyle="italic",
    )

    label_ax.text(
        0.5,
        0.02,
        f"{count}/{class_support} samples",
        ha="center",
        va="center",
        fontsize=9,
        color="#555555",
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
    dpi=400,
    bbox_inches="tight",
    pad_inches=0.15,
)

plt.close(fig)


# --------------------------------------------------
# Save top confusion statistics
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
# Save individual scatter coordinates
# --------------------------------------------------
#
# Allows verification that each prediction has
# exactly one scatter point.
# --------------------------------------------------

sample_coordinates = pd.DataFrame({
    "sample_index": np.arange(n_samples),
    "true_class_id": predictions["true_class_id"],
    "predicted_class_id": predictions["predicted_class_id"],
    "true_species": predictions["true_species"],
    "predicted_species": predictions["predicted_species"],
    "true_matrix_index": true_indices,
    "predicted_matrix_index": predicted_indices,
    "scatter_x": x,
    "scatter_y": y,
    "is_correct": is_correct,
})

if "image_path" in predictions.columns:

    sample_coordinates["image_path"] = (
        predictions["image_path"]
    )

if "confidence" in predictions.columns:

    sample_coordinates["confidence"] = (
        predictions["confidence"]
    )

coordinates_path = (
    output_dir
    / f"{prefix}_sample_coordinates.csv"
)

sample_coordinates.to_csv(
    coordinates_path,
    index=False,
)

assert len(sample_coordinates) == n_samples


# --------------------------------------------------
# Finished
# --------------------------------------------------

print("\nVerification:")
print(f"CSV predictions: {n_samples}")
print(f"Main scatter points: {len(x)}")
print(f"Correct points: {n_correct}")
print(f"Incorrect points: {n_incorrect}")
print(f"Saved coordinate rows: {len(sample_coordinates)}")

print("\nSaved:")
print(png_path)
print(pdf_path)
print(csv_path)
print(mapping_path)
print(coordinates_path)

print("\nDone.")

PYTHON