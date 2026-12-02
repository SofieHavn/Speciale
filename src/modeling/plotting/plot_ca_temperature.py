import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter


LEVELS = ["order", "family", "genus"]

DISTRIBUTIONS = [
    {
        "source": "classifier",
        "temperature": 1.0,
        "label": "Classifier",
        "color": "#264653",
        "linestyle": "--",
        "zorder": 4,
    },
    {
        "source": "induced",
        "temperature": 1.0,
        "label": "Raw induced",
        "color": "#E76F51",
        "linestyle": "-",
        "zorder": 2,
    },
    {
        "source": "induced",
        "temperature": 2.0,
        "label": "Induced (T = 2)",
        "color": "#2A9D8F",
        "linestyle": "-",
        "zorder": 3,
    },
]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "legend.fontsize": 11,
})


def plot_temperature_distributions(
    csv_path,
    output_dir,
    log_scale=False,
):
    df = pd.read_csv(csv_path)

    required_columns = {
        "level",
        "source",
        "temperature",
        "bin_left",
        "bin_right",
        "count",
        "fraction",
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(12, 4.2),
        sharex=True,
        sharey=True,
    )

    for index, (ax, level) in enumerate(zip(axes, LEVELS)):
        level_data = df.loc[df["level"] == level]

        for distribution in DISTRIBUTIONS:
            selected = level_data.loc[
                (
                    level_data["source"]
                    == distribution["source"]
                )
                & np.isclose(
                    level_data["temperature"],
                    distribution["temperature"],
                )
            ].sort_values("bin_left")

            if selected.empty:
                raise ValueError(
                    f"Missing distribution: "
                    f"{level}, {distribution['label']}"
                )

            if not np.isclose(selected["fraction"].sum(), 1.0):
                raise ValueError(
                    f"Fractions do not sum to one: "
                    f"{level}, {distribution['label']}"
                )

            bin_centers = (
                selected["bin_left"].to_numpy()
                + selected["bin_right"].to_numpy()
            ) / 2

            fractions = selected["fraction"].to_numpy(
                dtype=float
            )

            if log_scale:
                fractions = np.where(
                    fractions > 0,
                    fractions,
                    np.nan,
                )

            ax.plot(
                bin_centers,
                fractions,
                color=distribution["color"],
                linestyle=distribution["linestyle"],
                label=distribution["label"],
                zorder=distribution["zorder"],
                linewidth=2,
                marker="o",
                markersize=3,
            )

        ax.set_title(level.capitalize())

        ax.text(
            0.03,
            0.96,
            f"{chr(97 + index)})",
            transform=ax.transAxes,
            fontsize=13,
            fontweight="bold",
            va="top",
        )

        ax.set_xlim(0, 1)
        ax.set_xticks(np.linspace(0, 1, 6))

        ax.grid(
            True,
            alpha=0.2,
            linewidth=0.7,
        )

        ax.set_axisbelow(True)

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        if log_scale:
            ax.set_yscale("log")
            ax.set_ylim(top=1.1)
        else:
            ax.set_ylim(0, 1.02)
            ax.yaxis.set_major_formatter(
                PercentFormatter(xmax=1)
            )

    axes[0].set_ylabel("Fraction of samples")

    fig.supxlabel(
        "Maximum class probability",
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
        "Effect of temperature scaling on induced prediction confidence",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    fig.subplots_adjust(
        left=0.075,
        right=0.985,
        bottom=0.24,
        top=0.84,
        wspace=0.15,
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    dataset_key = csv_path.stem.replace(
        "_ca_prediction_confidence_distributions",
        "",
    )

    scale_name = "log" if log_scale else "linear"

    output_prefix = (
        output_dir
        / f"{dataset_key}_ca_temperature_{scale_name}"
    )

    for extension in ["png", "pdf"]:
        output_path = Path(
            f"{output_prefix}.{extension}"
        )

        fig.savefig(
            output_path,
            dpi=350,
            bbox_inches="tight",
            pad_inches=0.05,
            facecolor="white",
        )

        print(f"Saved: {output_path}")

    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--csv",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
    )

    args = parser.parse_args()

    for log_scale in [False, True]:
        plot_temperature_distributions(
            csv_path=args.csv,
            output_dir=args.output_dir,
            log_scale=log_scale,
        )


if __name__ == "__main__":
    main()