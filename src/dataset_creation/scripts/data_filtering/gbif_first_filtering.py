import sys
from pathlib import Path

sys.path.append(
    str(Path(__file__).resolve().parents[1])
)

from src.dataset_creation.config import EXTERNAL_GBIF

from src.dataset_creation.utils.gbif_processing import (
    load_gbif_data,
    create_counts,
    print_summary,
    find_small_taxa,
    remove_small_taxa,
    print_filtering_summary,
    save_results,
)


# ============================================================
# Configuration
# ============================================================

DOMAIN = "plants"
FLAG = "EUROPE"

THRESHOLD = 100


# ============================================================
# Paths
# ============================================================

INPUT = (
    Path(EXTERNAL_GBIF)
    / DOMAIN
    / "occurrences"
    / "occurrence.txt"
)

OUTPUT_DIR = (
    Path(EXTERNAL_GBIF)
    / DOMAIN
    / "occurrences"
    / "first_filtering"
)


# ============================================================
# Main
# ============================================================

def main():

    print(f"Domain: {DOMAIN}")
    print(f"Geography: {FLAG}")
    print("Using species list: False")
    print(f"Input: {INPUT}")

    # --------------------------------------------------------
    # Load and filter GBIF
    #
    # species_to_keep=None means:
    # do NOT apply a species-list filter.
    # --------------------------------------------------------

    df = load_gbif_data(
        input_file=INPUT,
        domain=DOMAIN,
        flag=FLAG,
        species_to_keep=None,
    )

    # --------------------------------------------------------
    # Counts
    # --------------------------------------------------------

    (
        species_counts,
        genus_counts,
        family_counts,
    ) = create_counts(df)

    print_summary(
        df,
        species_counts,
        genus_counts,
        family_counts,
    )

    # --------------------------------------------------------
    # Rare taxa
    # --------------------------------------------------------

    (
        small_species,
        small_genera,
        small_families,
    ) = find_small_taxa(
        species_counts,
        genus_counts,
        family_counts,
        threshold=THRESHOLD,
    )

    # --------------------------------------------------------
    # Remove rare taxa
    # --------------------------------------------------------

    df_filtered = remove_small_taxa(
        df,
        species_counts,
        genus_counts,
        family_counts,
        threshold=THRESHOLD,
    )

    print_filtering_summary(
        df,
        df_filtered,
        THRESHOLD,
    )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    file_suffix = (
        f"{FLAG}"
    )

    save_results(
        df=df,
        df_filtered=df_filtered,
        species_counts=species_counts,
        genus_counts=genus_counts,
        family_counts=family_counts,
        small_species=small_species,
        small_genera=small_genera,
        small_families=small_families,
        output_dir=OUTPUT_DIR,
        file_suffix=file_suffix,
    )


if __name__ == "__main__":
    main()