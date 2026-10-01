import sys
from pathlib import Path

sys.path.append(
    str(Path(__file__).resolve().parents[1])
)

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from src.dataset_creation.config import EXTERNAL_GBIF,COLOR_PALETTE
from src.dataset_creation.utils.taxons import TAXON_PLURALS


# ============================================================
# Configuration
# ============================================================

DOMAIN = "insects"
FLAG = "EUROPE"

THRESHOLD = 100
CROP_LIST = "fao_short"


# ============================================================
# Paths
# ============================================================

INPUT_DIR = (
    Path(EXTERNAL_GBIF)
    / DOMAIN
    / "occurrences"
    / "second_filtering"
)

OUTPUT_DIR = (
    Path(EXTERNAL_GBIF)
    / DOMAIN
    / "occurrences"
    / "description"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print(OUTPUT_DIR)

INPUT_PATH_ALL_OCCURRENCES = (
    INPUT_DIR
    / f"occurrences_filtered_{FLAG}_crop_list_{CROP_LIST}.csv"
)

INPUT_PATH_SPECIES_COUNTS = (
    INPUT_DIR
    / f"species_counts_{FLAG}_crop_list_{CROP_LIST}.csv"
)

INPUT_PATH_GENUS_COUNTS = (
    INPUT_DIR
    / f"genus_counts_{FLAG}_crop_list_{CROP_LIST}.csv"
)

INPUT_PATH_FAMILY_COUNTS = (
    INPUT_DIR
    / f"family_counts_{FLAG}_crop_list_{CROP_LIST}.csv"
)


# ============================================================
# Read counts
# ============================================================

species_counts = pd.read_csv(INPUT_PATH_SPECIES_COUNTS)
genus_counts = pd.read_csv(INPUT_PATH_GENUS_COUNTS)
family_counts = pd.read_csv(INPUT_PATH_FAMILY_COUNTS)


# ============================================================
# Inspect columns
# ============================================================

print("Species counts:")
print(species_counts.columns.tolist())

print("\nGenus counts:")
print(genus_counts.columns.tolist())

print("\nFamily counts:")
print(family_counts.columns.tolist())


# ============================================================
# Filter taxa with > THRESHOLD samples
# ============================================================

def filter_counts(df, threshold=THRESHOLD):
    """
    Keep only taxa with strictly more than `threshold` samples.
    """
    count_column = df.columns[-1]

    return (
        df[df[count_column] > threshold]
        .sort_values(count_column, ascending=False)
        .reset_index(drop=True)
    )


species_counts = filter_counts(species_counts)
genus_counts = filter_counts(genus_counts)
family_counts = filter_counts(family_counts)


# ============================================================
# Print summary
# ============================================================

print(
    f"\nSpecies with > {THRESHOLD} samples: "
    f"{len(species_counts):,}"
)

print(
    f"Genera with > {THRESHOLD} samples: "
    f"{len(genus_counts):,}"
)

print(
    f"Families with > {THRESHOLD} samples: "
    f"{len(family_counts):,}"
)


# ============================================================
# Plotting function
# ============================================================

def make_barplot(
    counts,
    taxon,
    output_path,
):
    
    

    count_column = counts.columns[-1]
    name_column = counts.columns[0]

    # Sort from smallest to largest
    plot_data = counts.sort_values(
        count_column,
        ascending=True,
    ).reset_index(drop=True)

    # --------------------------------------------------------
    # Select data to plot
    # --------------------------------------------------------
    if len(plot_data) > 40:
        n_keep = 20

        bottom_data = plot_data.iloc[:n_keep]
        top_data = plot_data.iloc[-n_keep:]

        omitted = len(plot_data) - 40
        has_gap = True

        # Positions:
        # 0-19  = lowest 20
        # 20-21 = vertical gap
        # 22-41 = highest 20
        bottom_y = list(range(n_keep))
        gap_size = 3
        top_start = n_keep + gap_size
        top_y = list(range(top_start, top_start + n_keep))

        y_positions = bottom_y + top_y
        labels = (
            bottom_data[name_column].astype(str).tolist()
            + top_data[name_column].astype(str).tolist()
        )

        values = (
            bottom_data[count_column].tolist()
            + top_data[count_column].tolist()
        )

    else:
        has_gap = False
        omitted = 0

        y_positions = list(range(len(plot_data)))

        labels = plot_data[name_column].astype(str).tolist()
        values = plot_data[count_column].tolist()

    # --------------------------------------------------------
    # Figure
    # --------------------------------------------------------
    fig_height = max(
        6,
        len(y_positions) * 0.25,
    )

    fig, ax = plt.subplots(
        figsize=(10, fig_height)
    )

    # --------------------------------------------------------
    # Bars
    # --------------------------------------------------------
    ax.barh(
        y_positions,
        values,
        color=COLOR_PALETTE[DOMAIN]["mid"],
    )

    ax.margins(x=0.08)

    # --------------------------------------------------------
    # Y-axis
    # --------------------------------------------------------
        # --------------------------------------------------------
    # Y-axis
    # --------------------------------------------------------
    if has_gap:
        gap_center = n_keep + gap_size / 2 - 0.5
        gap_y = gap_center

        tick_positions = (
            y_positions[:n_keep]
            + [gap_y]
            + y_positions[n_keep:]
        )

        tick_labels = (
            labels[:n_keep]
            + [
                f"⋮\n{omitted:,} {TAXON_PLURALS.get(taxon, taxon)} omitted\n⋮"
            ]
            + labels[n_keep:]
        )

        ax.set_yticks(tick_positions)
        ax.set_yticklabels(tick_labels)

    else:
        ax.set_yticks(y_positions)
        ax.set_yticklabels(labels)

    ax.set_ylabel(taxon.capitalize())
    ax.set_xlabel("Number of occurrences")

    ax.set_title(
        f"Occurrences per {taxon}"
    )

    # --------------------------------------------------------
    # Grid
    # --------------------------------------------------------
    ax.grid(
        axis="x",
        linestyle="--",
        alpha=0.4,
    )

    ax.set_axisbelow(True)

    ax.xaxis.set_major_formatter(
        FuncFormatter(lambda x, pos: f"{int(x):,}")
    )

    # --------------------------------------------------------
    # Count labels
    # --------------------------------------------------------
    for y, value in zip(y_positions, values):
        ax.text(
            value,
            y,
            f" {value:,}",
            va="center",
            ha="left",
            fontsize=8,
        )

    # --------------------------------------------------------
    # Grid
    # --------------------------------------------------------
    ax.grid(
        axis="x",
        linestyle="--",
        alpha=0.4,
    )

    ax.set_axisbelow(True)

    ax.xaxis.set_major_formatter(
        FuncFormatter(lambda x, pos: f"{int(x):,}")
    )

    # --------------------------------------------------------
    # Count labels at the end of each bar
    # --------------------------------------------------------
    for y, value in zip(y_positions, values):
        ax.text(
            value,
            y,
            f" {value:,}",
            va="center",
            ha="left",
            fontsize=8,
        )

    # --------------------------------------------------------
    # Indicate omitted taxa
    # --------------------------------------------------------
    if has_gap:
        gap_center = n_keep + gap_size / 2 - 0.5

        # Horizontal dotted separator lines
        # ax.axhline(
        #     n_keep - 0.5,
        #     color="gray",
        #     linestyle=":",
        #     linewidth=1,
        #     alpha=0.7,
        # )

        # ax.axhline(
        #     top_start - 0.5,
        #     color="gray",
        #     linestyle=":",
        #     linewidth=1,
        #     alpha=0.7,
        # )

        # Text in the vertical gap
    

    # --------------------------------------------------------
    # Layout
    # --------------------------------------------------------
    plt.tight_layout()

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Saved: {output_path}")


def count_retained_taxons(domain, dataset_path, counts_df, taxon):
    """
    Count the number of unique taxons in the original dataset.
    """
    old_taxons = pd.read_csv(dataset_path)[taxon]
    new_taxons = counts_df[taxon]

    unique_old_taxons = set(old_taxons.dropna())
    unique_new_taxons = set(new_taxons.dropna())

    # print number of taxons from the original dataset that are still in the new dataset
    retained_taxons = unique_old_taxons.intersection(unique_new_taxons)
    print(
        f"{TAXON_PLURALS.get(taxon, taxon).capitalize()} in original {domain} dataset: "
        f"{len(unique_old_taxons):,}"
    )

    print(
            f"{TAXON_PLURALS.get(taxon, taxon).capitalize()} in filtered {domain} dataset: "
            f"{len(unique_new_taxons):,}"
        )

    print(
        f"{TAXON_PLURALS.get(taxon, taxon).capitalize()} retained after filtering: "
        f"{len(retained_taxons):,}"
    )

    print("\n")

# ============================================================
# Make plots
# ============================================================

make_barplot(
    species_counts,
    "species",
    OUTPUT_DIR
    / f"samples_per_species_{FLAG}_{CROP_LIST}.png",
)

make_barplot(
    genus_counts,
    "genus",
    OUTPUT_DIR
    / f"samples_per_genus_{FLAG}_{CROP_LIST}.png",
)

make_barplot(
    family_counts,
    "family",
    OUTPUT_DIR
    / f"samples_per_family_{FLAG}_{CROP_LIST}.png",
)

if DOMAIN == "plants":
    cnw_path = ( "../data/cnw_hierarchy_label.csv")

    print("\nCounting retained taxons in CNW dataset...")
    count_retained_taxons(DOMAIN, cnw_path, species_counts, "species")
    count_retained_taxons(DOMAIN, cnw_path, genus_counts, "genus")
    count_retained_taxons(DOMAIN, cnw_path, family_counts, "family")

else:
    bjerge_path = ( "../data/bjerge2023_hierarchy_label.csv")
    ip102_path = ( "../data/IP102_hierarchy_all_matches.csv")

    print("\nCounting retained taxons in Bjerge dataset...")
    count_retained_taxons(DOMAIN, bjerge_path, species_counts, "species")
    count_retained_taxons(DOMAIN, bjerge_path, genus_counts, "genus")
    count_retained_taxons(DOMAIN, bjerge_path, family_counts, "family")

    print("\nCounting retained taxons in IP102 dataset...")
    count_retained_taxons(DOMAIN, ip102_path, species_counts, "species")
    count_retained_taxons(DOMAIN, ip102_path, genus_counts, "genus")
    count_retained_taxons(DOMAIN, ip102_path, family_counts, "family")
