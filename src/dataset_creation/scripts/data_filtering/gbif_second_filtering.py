import sys
from pathlib import Path

sys.path.append(
    str(Path(__file__).resolve().parents[4])
)

import pandas as pd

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
CROP_LIST = "fao_short"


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
    / "second_filtering"
)


# ============================================================
# Load species list
# ============================================================

def load_species_list():

    species_to_keep_path = (
        Path(EXTERNAL_GBIF)
        / DOMAIN
        / "occurrences"
        / "filtered_species"
        / (
            f"species_interactions_{FLAG}_"
            f"{CROP_LIST}.csv"
        )
    )

    species_to_keep_df = pd.read_csv(
        species_to_keep_path
    )

    species_to_keep = (
        species_to_keep_df["species"]
    )

    # --------------------------------------------------------
    # Add crop species for plants
    # --------------------------------------------------------

    if DOMAIN == "plants":

        if CROP_LIST is not None:
            crops_to_keep_path = (
                Path(__file__).resolve().parent.parent.parent.parent.parent
                / "data" / "scientific_names" / f"crops.txt"
            )

            crops_to_keep = pd.read_csv(
                crops_to_keep_path,  header=None)[0]


            species_to_keep = pd.concat(
                [
                    species_to_keep,
                    crops_to_keep,
                ],
                ignore_index=True,
            )

            species_to_keep = set(
                species_to_keep.dropna()
            )

            print(
                f"Species in filter list: "
                f"{len(species_to_keep):,}"
            )

            print(
                f"Species in filter list: "
                f"{species_to_keep}"
            )

            return species_to_keep
        else:
            return []

    return species_to_keep

    


# ============================================================
# Main
# ============================================================

def main():

    print(f"Domain: {DOMAIN}")
    print(f"Geography: {FLAG}")
    print("Using species list: True")
    print(
        f"Crop list: "
        f"{CROP_LIST}"
    )
    print(f"Input: {INPUT}")

    species_to_keep = load_species_list()

    # --------------------------------------------------------
    # Load and filter GBIF
    # --------------------------------------------------------

    df = load_gbif_data(
        input_file=INPUT,
        domain=DOMAIN,
        flag=FLAG,
        species_to_keep=species_to_keep,
    )

    if species_to_keep is not None:
        observed_species = set(df["species"].dropna().unique())
        missing_species = sorted(set(species_to_keep) - observed_species)

        print(
            f"Species in filter list with no matching {FLAG} occurrences: "
            f"{len(missing_species)}"
        )
        for species in missing_species:
            print(f"  {species}")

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
        f"{FLAG}_"
        f"crop_list_"
        f"{CROP_LIST}"
    )

    print(df_filtered.head())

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
        threshold=THRESHOLD,
    )


if __name__ == "__main__":
    main()
