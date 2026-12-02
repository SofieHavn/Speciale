import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


LEVELS = ["order", "family", "genus"]

DISTRIBUTIONS = [
    ("classifier", "Classifier", "#264653"),
    ("raw_induced", "Raw induced", "#E76F51"),
    ("scaled_induced", "Scaled induced (T = 2)", "#2A9D8F"),
]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "legend.fontsize": 11,
})


def load_logits(analysis_dir, dataset_key, level):

    path = (
        analysis_dir
        / f"{dataset_key}_{level}_ca_logits.npz"
    )

    print(f"Loading: {path}")

    with np.load(path) as data:
        logits = {
            source: data[source]
            for source, _, _ in DISTRIBUTIONS
        }

    shapes = {values.shape for values in logits.values()}

    if len(shapes) != 1:
        raise ValueError(f"Inconsistent shapes: {path}")

    for source, values in logits.items():
        if values.ndim != 2 or not np.isfinite(values).all():
            raise ValueError(f"Invalid logits: {path}, {source}")

    return logits


def save_figure(fig, output_dir, filename):

    output_dir.mkdir(parents=True, exist_ok=True)

    for extension in ["png", "pdf"]:

        path = output_dir / f"{filename}.{extension}"

        fig.savefig(
            path,
            dpi=350,
            bbox_inches="tight",
            pad_inches=0.05,
            facecolor="white",
        )

        print(f"Saved: {path}")

    plt.close(fig)


def style_axis(ax):

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.grid(
        axis="y",
        alpha=0.2,
        linewidth=0.7,
    )

    ax.set_axisbelow(True)


def plot_logit_values(
    analysis_dir,
    dataset_key,
    output_dir,
    sample_index,
):

    fig, axes = plt.subplots(
        1, 3,
        figsize=(14, 4.5),
    )

    for index, (ax, level) in enumerate(
        zip(axes, LEVELS)
    ):

        logits = load_logits(
            analysis_dir,
            dataset_key,
            level,
        )

        if not 0 <= sample_index < len(logits["classifier"]):
            raise IndexError(
                f"Invalid sample index: {sample_index}"
            )

        num_classes = logits["classifier"].shape[1]
        class_indices = np.arange(num_classes)

        bar_width = 0.27

        for dist_index, (source, label, color) in enumerate(
            DISTRIBUTIONS
        ):

            values = logits[source][sample_index]

            offsets = (dist_index - 1) * bar_width

            ax.bar(
                class_indices + offsets,
                values,
                width=bar_width,
                color=color,
                label=label,
                linewidth=0,
            )

        ax.axhline(
            0,
            color="gray",
            linewidth=0.8,
        )

        ax.set_title(level.capitalize())

        ax.text(
            0.03,
            0.96,
            f"{chr(97 + index)})",
            transform=ax.transAxes,
            fontweight="bold",
            fontsize=13,
            va="top",
        )

        ax.set_xlim(-0.5, num_classes - 0.5)

        style_axis(ax)

        del logits

    axes[0].set_ylabel("Logit value")

    fig.supxlabel(
        "Class index",
        y=0.11,
    )

    handles, labels = axes[0].get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.015),
        ncol=3,
        frameon=False,
    )

    fig.suptitle(
        "Effect of temperature scaling on induced logits",
        fontsize=14,
        fontweight="bold",
    )

    fig.subplots_adjust(
        left=0.075,
        right=0.985,
        bottom=0.24,
        top=0.85,
        wspace=0.30,
    )

    save_figure(
        fig,
        output_dir,
        f"{dataset_key}_ca_logit_values_sample_{sample_index}",
    )


def plot_logit_spread(
    analysis_dir,
    dataset_key,
    output_dir,
):

    fig, ax = plt.subplots(
        figsize=(9, 5),
    )

    group_positions = np.arange(len(LEVELS))
    offsets = [-0.25, 0.0, 0.25]

    legend_handles = []

    for level_index, level in enumerate(LEVELS):

        logits = load_logits(
            analysis_dir,
            dataset_key,
            level,
        )

        for dist_index, (source, label, color) in enumerate(
            DISTRIBUTIONS
        ):

            # Standard deviation across classes
            # calculated separately for each image.
            spread = np.std(
                logits[source],
                axis=1,
                dtype=np.float64,
            )

            position = (
                group_positions[level_index]
                + offsets[dist_index]
            )

            boxplot = ax.boxplot(
                spread,
                positions=[position],
                widths=0.21,
                patch_artist=True,
                showfliers=False,
                manage_ticks=False,
                boxprops={
                    "facecolor": color,
                    "edgecolor": color,
                    "alpha": 0.55,
                },
                medianprops={
                    "color": "black",
                    "linewidth": 1.5,
                },
                whiskerprops={
                    "color": color,
                    "linewidth": 1.2,
                },
                capprops={
                    "color": color,
                    "linewidth": 1.2,
                },
            )

            if level_index == 0:
                legend_handles.append(
                    boxplot["boxes"][0]
                )

            print(
                f"{level:8s} | "
                f"{source:15s} | "
                f"mean={spread.mean():.4f} | "
                f"median={np.median(spread):.4f} | "
                f"Q1={np.percentile(spread, 25):.4f} | "
                f"Q3={np.percentile(spread, 75):.4f}"
            )

        del logits

    ax.set_xticks(group_positions)

    ax.set_xticklabels([
        level.capitalize()
        for level in LEVELS
    ])

    ax.set_ylabel("Standard deviation of logits")
    ax.set_xlabel("Taxonomic level")

    ax.set_ylim(bottom=0)

    ax.set_title(
        "Logit spread across images",
        fontsize=14,
        fontweight="bold",
        pad=15,
    )

    style_axis(ax)

    fig.legend(
        legend_handles,
        [
            label
            for _, label, _ in DISTRIBUTIONS
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.015),
        ncol=3,
        frameon=False,
    )

    fig.subplots_adjust(
        left=0.12,
        right=0.98,
        bottom=0.22,
        top=0.88,
    )

    save_figure(
        fig,
        output_dir,
        f"{dataset_key}_ca_logit_spread",
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--analysis-dir",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--dataset-key",
        required=True,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--sample-index",
        type=int,
        default=0,
    )

    args = parser.parse_args()

    plot_logit_values(
        analysis_dir=args.analysis_dir,
        dataset_key=args.dataset_key,
        output_dir=args.output_dir,
        sample_index=args.sample_index,
    )

    plot_logit_spread(
        analysis_dir=args.analysis_dir,
        dataset_key=args.dataset_key,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()