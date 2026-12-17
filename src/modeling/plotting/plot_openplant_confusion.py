import argparse
import re
from pathlib import Path
from textwrap import fill

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.patches import Circle
from matplotlib.textpath import TextPath
from matplotlib.ticker import MaxNLocator
from PIL import Image
from torchvision import transforms


# ============================================================
# Configuration
# ============================================================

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

image_transform = transforms.Compose([
    transforms.Resize(224),
    transforms.CenterCrop(224),
])


def load_model_image(row):

    image_path = Path(str(row["image_path"]))

    with Image.open(image_path) as image:

        image = image.convert("RGB")
        bbox = row.get("bbox")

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


def show_example(axis, candidates, fallback_candidates=None):

    axis.axis("off")

    sources = [(candidates, False)]
    if fallback_candidates is not None:
        sources.append((fallback_candidates, True))

    for source, is_fallback in sources:
        for _, candidate in source.iterrows():

            try:
                image = load_model_image(candidate)

                axis.imshow(
                    image,
                    interpolation="nearest",
                )

                return is_fallback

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
    return False


# ============================================================
# Main plotting function
# ============================================================

def plot_confusion(
    predictions, output_dir, dataset_key, top5_only=False, gbif_predictions=None
):

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ========================================================
    # Load predictions
    # ========================================================

    df = pd.read_csv(predictions)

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

    gbif = None
    if gbif_predictions is not None:
        gbif = pd.read_csv(gbif_predictions)
        missing_gbif = required_columns - set(gbif.columns)
        if missing_gbif:
            raise ValueError(f"Missing GBIF predictions columns: {missing_gbif}")
        if gbif.empty:
            raise ValueError("GBIF predictions CSV is empty")

    for column in ["true_class_id", "predicted_class_id"]:

        values = pd.to_numeric(
            df[column],
            errors="raise",
        )

        if (
            not np.isfinite(values).all()
            or not (values % 1 == 0).all()
        ):
            raise ValueError(
                f"Invalid class IDs: {column}"
            )

        df[column] = values.astype("int64")

    # ========================================================
    # Class IDs and species names
    # ========================================================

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

    # ========================================================
    # Row-normalized confusion matrix
    # ========================================================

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

    # ========================================================
    # Top 5 most confused species
    # ========================================================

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

    accuracy = np.trace(counts) / len(df)

    if top5_only:
        selected = top["true_index"].to_numpy()
        included = np.zeros(n_classes, dtype=bool)
        included[selected] = True
        included |= (counts[selected, :] > 0).any(axis=0)
        included |= (counts[:, selected] > 0).any(axis=1)
        positions = np.flatnonzero(included)
        remapped = np.full(n_classes, -1, dtype=int)
        remapped[positions] = np.arange(len(positions))
        top["true_index"] = remapped[top["true_index"].to_numpy()]
        top["predicted_index"] = remapped[top["predicted_index"].to_numpy()]
        ids = ids[positions]
        support = support[positions]
        rates = rates[np.ix_(positions, positions)]
        n_classes = len(ids)

    # ========================================================
    # Compact figure layout
    #
    # All dimensions are specified in inches.
    # This avoids unnecessary whitespace from GridSpec.
    # ========================================================

    image_size = 1.55
    image_gap = 0.45
    panel_width = len(top) * image_size + (len(top) - 1) * image_gap
    matrix_size = max(panel_width, 5.0)

    left_margin = 0.70
    right_margin = 0.15
    bottom_margin = 0.25
    top_margin = 0.90

    colorbar_gap = 0.12
    colorbar_width = 0.23

    matrix_x = left_margin
    predicted_image_y = bottom_margin
    true_image_y = predicted_image_y + image_size + 0.70
    panel_title_y = true_image_y + image_size + 1.15
    matrix_y = panel_title_y + 0.85

    colorbar_x = (
        matrix_x
        + matrix_size
        + colorbar_gap
    )

    fig_width = (
        colorbar_x
        + colorbar_width
        + right_margin
    )

    fig_height = (
        matrix_y
        + matrix_size
        + top_margin
    )

    fig = plt.figure(
        figsize=(fig_width, fig_height),
        facecolor="white",
    )

    def add_axis(x, y, width, height):

        return fig.add_axes([
            x / fig_width,
            y / fig_height,
            width / fig_width,
            height / fig_height,
        ])

    def add_text(x, y, text, **kwargs):

        return fig.text(
            x / fig_width,
            y / fig_height,
            text,
            **kwargs,
        )

    # ========================================================
    # Panel a: confusion matrix
    # ========================================================

    ax = add_axis(
        matrix_x,
        matrix_y,
        matrix_size,
        matrix_size,
    )

    cax = add_axis(
        colorbar_x,
        matrix_y,
        colorbar_width,
        matrix_size,
    )

    im = ax.imshow(
        rates,
        cmap=CMAP,
        vmin=0,
        vmax=1,
        interpolation="nearest",
        aspect="equal",
        origin="upper",
    )

    ax.set_xlabel(
        "Predicted class index",
        fontsize=12,
        labelpad=8,
    )

    ax.set_ylabel(
        "True class index",
        fontsize=12,
        labelpad=8,
    )

    if top5_only:
        font = ax.xaxis.get_ticklabels()[0].get_fontproperties()
        widest_label = TextPath(
            (0, 0), "8" * len(str(n_classes - 1)), prop=font
        ).get_extents().width
        min_spacing = max(widest_label + 4, font.get_size_in_points() * 1.25)
        capacity = max(1, int(matrix_size * 72 / min_spacing))
        if n_classes <= capacity:
            ax.set_xticks(np.arange(n_classes))
            ax.set_yticks(np.arange(n_classes))
        else:
            ax.xaxis.set_major_locator(MaxNLocator(nbins=max(1, capacity - 1), integer=True))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=max(1, capacity - 1), integer=True))
    else:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=True))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=7, integer=True))

    ax.set_xlim(
        -0.5,
        n_classes - 0.5,
    )

    ax.set_ylim(
        n_classes - 0.5,
        -0.5,
    )

    colorbar = fig.colorbar(
        im,
        cax=cax,
    )

    colorbar.set_label(
        "Fraction of true-class samples",
        fontsize=11,
        labelpad=8,
    )

    panel_top = (
        matrix_y + matrix_size
    )

    title_y = panel_top + 0.65

    # Panel label a)

    add_text(
        matrix_x,
        title_y,
        "a)",
        fontsize=16,
        fontweight="bold",
        ha="left",
        va="center",
    )

    # Matrix title

    add_text(
        matrix_x + matrix_size / 2,
        title_y,
        "Species confusion matrix",
        fontsize=14,
        fontweight="bold",
        ha="center",
        va="center",
    )

    # ========================================================
    # Circle annotations
    # ========================================================

    circle_radius = np.sqrt(2) / 2

    for row in top.itertuples():

        x = row.predicted_index
        y = row.true_index

        circle = Circle(
            (x, y),
            radius=circle_radius,
            fill=False,
            edgecolor=HIGHLIGHT_COLOR,
            linewidth=1.2,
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

    # ========================================================
    # Panel b: top 5 confusion pairs
    # ========================================================

    add_text(
        matrix_x,
        panel_title_y,
        "b)",
        fontsize=16,
        fontweight="bold",
        ha="left",
        va="center",
    )

    # Panel title

    add_text(
        matrix_x + matrix_size / 2,
        panel_title_y,
        "Top 5 confusion pairs",
        fontsize=14,
        fontweight="bold",
        ha="center",
        va="center",
    )

    for label, image_y in [
        ("True species", true_image_y),
        ("Predicted species", predicted_image_y),
    ]:
        add_text(
            matrix_x - 0.12,
            image_y + image_size / 2,
            label,
            fontsize=10,
            fontweight="bold",
            rotation=90,
            ha="right",
            va="center",
        )

    correct = df.loc[
        df["true_class_id"]
        == df["predicted_class_id"]
    ]

    for i, row in enumerate(top.itertuples()):

        image_x = matrix_x + (matrix_size - panel_width) / 2 + i * (image_size + image_gap)

        true_ax = add_axis(
            image_x,
            true_image_y,
            image_size,
            image_size,
        )

        predicted_ax = add_axis(
            image_x,
            predicted_image_y,
            image_size,
            image_size,
        )

        # Actual misclassified image from this confusion pair.

        mistakes = df.loc[
            (df["true_class_id"] == row.true_class_id)
            & (
                df["predicted_class_id"]
                == row.predicted_class_id
            )
        ]

        # Prefer correctly classified examples from the plotted dataset.
        species_examples = df.loc[df["true_class_id"] == row.predicted_class_id]
        references = pd.concat([
            correct.loc[correct["true_class_id"] == row.predicted_class_id],
            species_examples.loc[
                species_examples["true_class_id"]
                != species_examples["predicted_class_id"]
            ],
        ])
        gbif_references = None
        if gbif is not None:
            gbif_references = gbif.loc[
                gbif["true_species"] == row.predicted_species
            ].copy()
            gbif_correct = (
                gbif_references["true_class_id"]
                == gbif_references["predicted_class_id"]
            )
            gbif_references = pd.concat([
                gbif_references.loc[gbif_correct],
                gbif_references.loc[~gbif_correct],
            ])

        show_example(
            true_ax,
            mistakes,
        )

        used_gbif = show_example(
            predicted_ax,
            references,
            gbif_references,
        )

        # Species names directly above images.

        add_text(
            image_x + image_size / 2,
            true_image_y + image_size + 0.07,
            fill(str(row.true_species), width=22),
            fontsize=10,
            fontstyle="italic",
            ha="center",
            va="bottom",
        )

        add_text(
            image_x + image_size / 2,
            predicted_image_y + image_size + 0.07,
            fill(str(row.predicted_species), width=22)
            + ("\n(GBIF reference)" if used_gbif else ""),
            fontsize=10,
            fontstyle="italic",
            ha="center",
            va="bottom",
        )

        # Rank, fraction and percentage.

        add_text(
            image_x + image_size / 2 - 0.55,
            true_image_y + image_size + 0.65,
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
        )

        add_text(
            image_x + image_size / 2 + 0.18,
            true_image_y + image_size + 0.76,
            f"{row.count}/{row.support}",
            ha="center",
            va="center",
            fontsize=11,
            fontweight="bold",
        )

        add_text(
            image_x + image_size / 2 + 0.18,
            true_image_y + image_size + 0.56,
            f"({row.rate:.1%})",
            ha="center",
            va="center",
            fontsize=10,
        )

    # ========================================================
    # Save outputs
    # ========================================================

    prefix = (
        output_dir
        / f"{dataset_key}_species_openplant_confusion_v3{'_top5' if top5_only else ''}"
    )

    top.to_csv(
        f"{prefix}_top_confusions.csv",
        index=False,
    )

    pd.DataFrame({
        "matrix_index": np.arange(n_classes),
        "class_id": ids,
        "class_name": [
            names.get(i, str(i))
            for i in ids
        ],
        "support": support,
    }).to_csv(
        f"{prefix}_class_index.csv",
        index=False,
    )

    for extension in ["png", "pdf"]:

        output_path = f"{prefix}.{extension}"

        fig.savefig(
            output_path,
            dpi=350,
            bbox_inches="tight",
            pad_inches=0.05,
            facecolor="white",
        )

        print(f"Saved: {output_path}")

    plt.close(fig)

    # ========================================================
    # Print summary
    # ========================================================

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
    print(
        f"Accuracy: "
        f"{accuracy:.2%}"
    )


# ============================================================
# Command-line arguments
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Plot a row-normalized species confusion matrix "
            "with examples of the top 5 confusion pairs."
        )
    )

    parser.add_argument(
        "--predictions",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--dataset-key",
        type=str,
        default="gbif_test",
    )

    parser.add_argument(
        "--top5-only",
        action="store_true",
        help=(
            "Show true species in the top five confusion pairs and every species "
            "confused with them in either direction."
        ),
    )

    parser.add_argument(
        "--gbif-predictions",
        type=Path,
        help=(
            "GBIF species predictions CSV used for reference images when no "
            "usable image of the predicted species exists in the plotted dataset."
        ),
    )

    args = parser.parse_args()

    plot_confusion(
        predictions=args.predictions,
        output_dir=args.output_dir,
        dataset_key=args.dataset_key,
        top5_only=args.top5_only,
        gbif_predictions=args.gbif_predictions,
    )


if __name__ == "__main__":
    main()