import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from pathlib import Path

import pandas as pd
from tqdm import tqdm

from src.dataset_creation.config import EXTERNAL_GBIF


# ============================================================
# Configuration
# ============================================================

#DOMAIN = "insects"
DOMAIN = "plants"
#FLAG = "DK"
FLAG = "EUROPE"
#FLAG = "WORLD"
THRESHOLD = 30
USE_SPECIES_LIST = True
EXTENDED_CROP_LIST = True

if USE_SPECIES_LIST:
    species_to_keep_path = EXTERNAL_GBIF + DOMAIN + '/occurrences/' + f"species_interactions_{FLAG}_extended{EXTENDED_CROP_LIST}.csv"

    species_to_keep_df = pd.read_csv(species_to_keep_path)
    species_to_keep = species_to_keep_df["species"]

    if DOMAIN == "plants":
        if EXTENDED_CROP_LIST:
            crops_to_keep_path = "../data/crops_extended.csv"
        else:
            crops_to_keep_path = "../data/crops.csv"
        
        crops_to_keep_df = pd.read_csv(crops_to_keep_path)
        crops_to_keep = crops_to_keep_df["species"]

        species_to_keep = pd.concat([species_to_keep, crops_to_keep], ignore_index=True)
        print(len(species_to_keep))

#print(species_to_keep)

if FLAG == "DK":
    GEO_LEVEL = "countryCode"
elif FLAG == "EUROPE":
    GEO_LEVEL = "continent"
else:
    GEO_LEVEL = None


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
)

OUTPUT = (
            OUTPUT_DIR
            / f"occurrences_{FLAG}_species_list{USE_SPECIES_LIST}_extended{EXTENDED_CROP_LIST}.csv"
        )

CHUNKSIZE = 100_000

USECOLS = [
    "species",
    "genus",
    "family",
    "class",
    "gbifID",
    "countryCode",
    "continent"
]


# ============================================================
# Read and filter GBIF data
# ============================================================

def load_gbif_data():

    chunks = []
    
    for chunk in tqdm(
        pd.read_csv(
            INPUT,
            sep="\t",
            usecols=USECOLS,
            chunksize=CHUNKSIZE,
            low_memory=False,
        ),
        desc="Reading GBIF",
        unit=" chunks",
    ):

        if FLAG == "WORLD":
            CRITERIA = pd.Series(True, index=chunk.index)
        else:
            CRITERIA = (chunk[GEO_LEVEL] == FLAG)

        if USE_SPECIES_LIST:
            CRITERIA = CRITERIA & chunk["species"].isin(species_to_keep)

        if DOMAIN == 'insects':
            CRITERIA = CRITERIA & (chunk["class"].isin(["Insecta", "Arachnida"]))

        # Filter as early as possible
        chunk = chunk[CRITERIA]

        if not chunk.empty:
            chunks.append(chunk)

    if not chunks:
        raise RuntimeError(
            f"No occurrences found for {FLAG}."
        )

    # Combine filtered chunks
    df = pd.concat(chunks, ignore_index=True)

    print(f"\nOccurrences after geographic/class filtering: {len(df):,}")

    # Remove duplicate GBIF occurrences
    before = len(df)

    df = df.drop_duplicates(
        subset="gbifID"
    )

    print(
        f"Removed {before - len(df):,} duplicate GBIF IDs"
    )

    print(
        f"Occurrences after removing duplicates: {len(df):,}"
    )

    return df


# ============================================================
# Create separate taxonomy count tables
# ============================================================

def create_counts(df):

    # --------------------------------------------------------
    # Species
    # --------------------------------------------------------

    species_counts = (
        df["species"]
        .dropna()
        .value_counts()
        .rename("occurrence_count")
        .reset_index()
        .rename(columns={"species": "species"})
    )

    # --------------------------------------------------------
    # Genus
    # --------------------------------------------------------

    genus_counts = (
        df["genus"]
        .dropna()
        .value_counts()
        .rename("occurrence_count")
        .reset_index()
        .rename(columns={"genus": "genus"})
    )

    # --------------------------------------------------------
    # Family
    # --------------------------------------------------------

    family_counts = (
        df["family"]
        .dropna()
        .value_counts()
        .rename("occurrence_count")
        .reset_index()
        .rename(columns={"family": "family"})
    )

    return (
        species_counts,
        genus_counts,
        family_counts,
    )


# ============================================================
# Print summary
# ============================================================

def print_summary(df, species_counts, genus_counts, family_counts):

    print("\n====================")
    print("SUMMARY")
    print("====================")

    print(
        f"Total occurrences: {len(df):,}"
    )

    print(
        f"Species: {len(species_counts):,}"
    )

    print(
        f"Genera: {len(genus_counts):,}"
    )

    print(
        f"Families: {len(family_counts):,}"
    )

    print("\nMissing taxonomy:")

    print(
        f"Species missing: "
        f"{df['species'].isna().sum():,}"
    )

    print(
        f"Genus missing: "
        f"{df['genus'].isna().sum():,}"
    )

    print(
        f"Family missing: "
        f"{df['family'].isna().sum():,}"
    )

    print("\nClasses:")

    print(
        df["class"].value_counts()
    )

    genera_missing_species = df.loc[
        df["species"].isna() & df["genus"].notna(),
        "genus"
    ].nunique()

    # Unique families with missing species AND genus
    families_missing_species_genus = df.loc[
        df["species"].isna() & df["genus"].isna(),
        "family"
    ].nunique()

    print(
        "Unique genera containing occurrences with missing species: "
        f"{genera_missing_species}"
    )

    print(
        "Unique families containing occurrences with missing species + genus: "
        f"{families_missing_species_genus}"
    )


# ============================================================
# Find taxa with fewer than 2 occurrences
# ============================================================

def find_small_taxa(
    species_counts,
    genus_counts,
    family_counts,
    threshold = 1
):

    small_species = species_counts[
        species_counts["occurrence_count"] <= threshold 
    ]

    small_genera = genus_counts[
        genus_counts["occurrence_count"] <= threshold
    ]

    small_families = family_counts[ 
        family_counts["occurrence_count"] <= threshold 
    ]

    print(f"\nTaxa with fewer than {threshold} occurrences:")

    print(
        f"Species: {len(small_species):,}"
    )

    print(
        f"Genera: {len(small_genera):,}"
    )

    print(
        f"Families: {len(small_families):,}"
    )

    return (
        small_species,
        small_genera,
        small_families,
    )

def remove_small_taxa(
    df,
    species_counts,
    genus_counts,
    family_counts,
    threshold=THRESHOLD
):
    # Taxa that have at least 2 occurrences
    valid_species = set(
        species_counts.loc[
            species_counts["occurrence_count"] > threshold,
            "species"
        ]
    )

    valid_genera = set(
        genus_counts.loc[
            genus_counts["occurrence_count"] > threshold,
            "genus"
        ]
    )

    valid_families = set(
        family_counts.loc[
            family_counts["occurrence_count"] > threshold,
            "family"
        ]
    )

    # Keep only occurrences belonging to taxa
    # with >= 2 occurrences at ALL three levels
    df_filtered = df[
        df["species"].isin(valid_species)
        & df["genus"].isin(valid_genera)
        & df["family"].isin(valid_families)
    ].copy()

    return df_filtered

# ============================================================
# Main
# ============================================================

def main():

    print(f"Domain: {DOMAIN}")
    print(f"Geography: {FLAG}")
    print(f"Input: {INPUT}")
    if USE_SPECIES_LIST:
        if EXTENDED_CROP_LIST:
            print(f"Using species list from extended crop list")
        else:
            print(f"Using species list from small crop list")
    else:
        print("Not using species list")

    # Load/filter data
    if OUTPUT.exists():
        print(f"Loading existing filtered data: {OUTPUT}")
        df = pd.read_csv(OUTPUT)
    else:
        df = load_gbif_data()

    # Create separate count tables
    (
        species_counts,
        genus_counts,
        family_counts,
    ) = create_counts(df)

    # Print information
    print_summary(
        df,
        species_counts,
        genus_counts,
        family_counts,
    )

    # Find rare taxa
    (
        small_species,
        small_genera,
        small_families,
    ) = find_small_taxa(
        species_counts,
        genus_counts,
        family_counts,
        threshold=THRESHOLD
    )

    df_filtered = remove_small_taxa(
        df,
        species_counts,
        genus_counts,
        family_counts,
        threshold=THRESHOLD
    )

    print("\n====================")
    print("AFTER REMOVING SMALL TAXA")
    print("====================")

    print(
        f"Occurrences before: "
        f"{len(df):,}"
    )

    print(
        f"Occurrences after removing < {THRESHOLD} "
        f"species/genus/family: "
        f"{len(df_filtered):,}"
    )

    print(
        f"Occurrences removed: "
        f"{len(df) - len(df_filtered):,}"
    )

    print(
        f"Percentage remaining: "
        f"{100 * len(df_filtered) / len(df):.2f}%"
    )

    filtered_species_counts = (
        df_filtered["species"]
        .dropna()
        .value_counts()
        .rename("occurrence_count")
        .reset_index()
    )

    filtered_genus_counts = (
        df_filtered["genus"]
        .dropna()
        .value_counts()
        .rename("occurrence_count")
        .reset_index()
    )

    filtered_family_counts = (
        df_filtered["family"]
        .dropna()
        .value_counts()
        .rename("occurrence_count")
        .reset_index()
    )

    print("\nRemaining taxa:")

    print(
        f"Species: "
        f"{len(filtered_species_counts):,}"
    )

    print(
        f"Genera: "
        f"{len(filtered_genus_counts):,}"
    )

    print(
        f"Families: "
        f"{len(filtered_family_counts):,}"
    )

    # --------------------------------------------------------
    # Save results
    # --------------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    filtered_df_file = (
        OUTPUT_DIR
        / f"occurrences_filtered_{FLAG}_species_list{USE_SPECIES_LIST}_extended{EXTENDED_CROP_LIST}.csv"
    )

    species_file = (
        OUTPUT_DIR
        / f"species_counts_{FLAG}_species_list{USE_SPECIES_LIST}_extended{EXTENDED_CROP_LIST}.csv"
    )

    genus_file = (
        OUTPUT_DIR
        / f"genus_counts_{FLAG}_species_list{USE_SPECIES_LIST}_extended{EXTENDED_CROP_LIST}.csv"
    )

    family_file = (
        OUTPUT_DIR
        / f"family_counts_{FLAG}_species_list{USE_SPECIES_LIST}_extended{EXTENDED_CROP_LIST}.csv"
    )

    small_species_file = (
        OUTPUT_DIR
        / f"species_t={THRESHOLD}_{FLAG}_species_list{USE_SPECIES_LIST}_extended{EXTENDED_CROP_LIST}.csv"
    )

    small_genus_file = (
        OUTPUT_DIR
        / f"genus_t={THRESHOLD}_{FLAG}_species_list{USE_SPECIES_LIST}_extended{EXTENDED_CROP_LIST}.csv"
    )

    small_family_file = (
        OUTPUT_DIR
        / f"family_t={THRESHOLD}_{FLAG}_species_list{USE_SPECIES_LIST}_extended{EXTENDED_CROP_LIST}.csv"
    )

    df.to_csv(
            OUTPUT,
            index=False,
        )

    df_filtered.to_csv(
        filtered_df_file,
        index=False,
    )

    species_counts.to_csv(
        species_file,
        index=False,
    )

    genus_counts.to_csv(
        genus_file,
        index=False,
    )

    family_counts.to_csv(
        family_file,
        index=False,
    )

    small_species.to_csv(
        small_species_file,
        index=False,
    )

    small_genera.to_csv(
        small_genus_file,
        index=False,
    )

    small_families.to_csv(
        small_family_file,
        index=False,
    )

    print("\nSaved:")

    print(species_file)
    print(genus_file)
    print(family_file)

    print("\nSaved rare-taxon files:")

    print(small_species_file)
    print(small_genus_file)
    print(small_family_file)


if __name__ == "__main__":
    main()