import sys 
import pandas as pd
from pathlib import Path
from tqdm import tqdm
sys.path.append(
    str(Path(__file__).resolve().parents[4])
)


CHUNKSIZE = 100_000

USECOLS = [
    "species",
    "genus",
    "family",
    "class",
    "order",
    "phylum",
    "kingdom",
    "gbifID",
    "countryCode",
    "continent",
    "scientificName"
]


# ============================================================
# Read and filter GBIF data
# ============================================================

def load_gbif_data(
    input_file,
    domain,
    flag,
    species_to_keep=None,
):
    """
    Read GBIF occurrence data in chunks and apply:

    1. Geographic filtering
    2. Optional species-list filtering
    3. Optional insect class filtering
    4. Duplicate GBIF ID removal
    """

    if flag == "DK":
        geo_level = "countryCode"
    elif flag == "EUROPE":
        geo_level = "continent"
    else:
        geo_level = None

    chunks = []

    for chunk in tqdm(
        pd.read_csv(
            input_file,
            sep="\t",
            usecols=USECOLS,
            chunksize=CHUNKSIZE,
            low_memory=False,
        ),
        desc="Reading GBIF",
        unit=" chunks",
    ):

        # ----------------------------------------------------
        # Geography
        # ----------------------------------------------------

        if flag == "WORLD":
            criteria = pd.Series(True, index=chunk.index)
        else:
            criteria = chunk[geo_level] == flag

        # ----------------------------------------------------
        # Optional species list
        # ----------------------------------------------------

        if species_to_keep is not None:
            criteria &= chunk["species"].isin(species_to_keep)

        # ----------------------------------------------------
        # Insects
        # ----------------------------------------------------

        if domain == "insects":
            criteria &= chunk["class"].isin(
                ["Insecta", "Arachnida"]
            )


        chunk = chunk[criteria]

        if not chunk.empty:
            chunks.append(chunk)

    if not chunks:
        raise RuntimeError(
            f"No occurrences found for {flag}."
        )

    df = pd.concat(
        chunks,
        ignore_index=True,
    )

    print(
        f"\nOccurrences after geographic/class/species filtering: "
        f"{len(df):,}"
    )

    # --------------------------------------------------------
    # Remove duplicate GBIF occurrences
    # --------------------------------------------------------

    before = len(df)

    df = df.drop_duplicates(
        subset="gbifID"
    )

    print(
        f"Removed {before - len(df):,} duplicate GBIF IDs"
    )

    print(
        f"Occurrences after removing duplicates: "
        f"{len(df):,}"
    )

    return df


# ============================================================
# Create taxonomy count tables
# ============================================================

def create_counts(df):

    species_counts = (
        df["species"]
        .dropna()
        .value_counts()
        .rename("occurrence_count")
        .reset_index()
        .rename(columns={"species": "species"})
    )

    genus_counts = (
        df["genus"]
        .dropna()
        .value_counts()
        .rename("occurrence_count")
        .reset_index()
        .rename(columns={"genus": "genus"})
    )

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

def print_summary(
    df,
    species_counts,
    genus_counts,
    family_counts,
):

    print("\n====================")
    print("SUMMARY")
    print("====================")

    print(f"Total occurrences: {len(df):,}")
    print(f"Species: {len(species_counts):,}")
    print(f"Genera: {len(genus_counts):,}")
    print(f"Families: {len(family_counts):,}")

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
    print(df["class"].value_counts())

    genera_missing_species = df.loc[
        df["species"].isna() & df["genus"].notna(),
        "genus",
    ].nunique()

    families_missing_species_genus = df.loc[
        df["species"].isna() & df["genus"].isna(),
        "family",
    ].nunique()

    print(
        "Unique genera containing occurrences with missing species: "
        f"{genera_missing_species}"
    )

    print(
        "Unique families containing occurrences with "
        f"missing species + genus: "
        f"{families_missing_species_genus}"
    )


# ============================================================
# Find rare taxa
# ============================================================

def find_small_taxa(
    species_counts,
    genus_counts,
    family_counts,
    threshold,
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

    print(
        f"\nTaxa with fewer than or equal to "
        f"{threshold} occurrences:"
    )

    print(f"Species: {len(small_species):,}")
    print(f"Genera: {len(small_genera):,}")
    print(f"Families: {len(small_families):,}")

    return (
        small_species,
        small_genera,
        small_families,
    )


# ============================================================
# Remove small taxa
# ============================================================

def remove_small_taxa(
    df,
    species_counts,
    genus_counts,
    family_counts,
    threshold,
):

    valid_species = set(
        species_counts.loc[
            species_counts["occurrence_count"] > threshold,
            "species",
        ]
    )

    valid_genera = set(
        genus_counts.loc[
            genus_counts["occurrence_count"] > threshold,
            "genus",
        ]
    )

    valid_families = set(
        family_counts.loc[
            family_counts["occurrence_count"] > threshold,
            "family",
        ]
    )

    df_filtered = df[
        df["species"].isin(valid_species)
        & df["genus"].isin(valid_genera)
        & df["family"].isin(valid_families)
    ].copy()

    return df_filtered


# ============================================================
# Print filtering results
# ============================================================

def print_filtering_summary(
    df,
    df_filtered,
    threshold,
):

    print("\n====================")
    print("AFTER REMOVING SMALL TAXA")
    print("====================")

    print(
        f"Occurrences before: "
        f"{len(df):,}"
    )

    print(
        f"Occurrences after removing <= {threshold} "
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
    )

    filtered_genus_counts = (
        df_filtered["genus"]
        .dropna()
        .value_counts()
    )

    filtered_family_counts = (
        df_filtered["family"]
        .dropna()
        .value_counts()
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


# ============================================================
# Save results
# ============================================================

def save_results(
    df,
    df_filtered,
    species_counts,
    genus_counts,
    family_counts,
    small_species,
    small_genera,
    small_families,
    output_dir,
    file_suffix,
    threshold = None
):

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    if threshold is not None:
        file_suffix_with_threshold = f"{threshold}_{file_suffix}"
    else:
        file_suffix_with_threshold = file_suffix

    files = {
        "occurrences": (
            output_dir
            / f"occurrences_{file_suffix}.csv"
        ),

        "filtered_occurrences": (
            output_dir
            / f"occurrences_filtered_{file_suffix}.csv"
        ),

        "species": (
            output_dir
            / f"species_counts_{file_suffix}.csv"
        ),

        "genus": (
            output_dir
            / f"genus_counts_{file_suffix}.csv"
        ),

        "family": (
            output_dir
            / f"family_counts_{file_suffix}.csv"
        ),

        "small_species": (
            output_dir
            / f"species_t={file_suffix_with_threshold}.csv"
        ),

        "small_genus": (
            output_dir
            / f"genus_t={file_suffix_with_threshold}.csv"
        ),

        "small_family": (
            output_dir
            / f"family_t={file_suffix_with_threshold}.csv"
        ),
    }

    df.to_csv(
        files["occurrences"],
        index=False,
    )

    df_filtered.to_csv(
        files["filtered_occurrences"],
        index=False,
    )

    species_counts.to_csv(
        files["species"],
        index=False,
    )

    genus_counts.to_csv(
        files["genus"],
        index=False,
    )

    family_counts.to_csv(
        files["family"],
        index=False,
    )

    small_species.to_csv(
        files["small_species"],
        index=False,
    )

    small_genera.to_csv(
        files["small_genus"],
        index=False,
    )

    small_families.to_csv(
        files["small_family"],
        index=False,
    )

    print("\nSaved:")

    for file in files.values():
        print(file)
