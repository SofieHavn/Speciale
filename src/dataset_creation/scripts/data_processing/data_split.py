
import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[3]))

import matplotlib
matplotlib.use("Agg")  # Plotting without a display on Hendrix

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

from config import EXTERNAL_GBIF, COLOR_PALETTE


# ============================================================
# Configuration
# ============================================================

DOMAIN = "insects"

LOCAL_DATA_DIR = Path(EXTERNAL_GBIF) / DOMAIN


HENDRIX_DATA_DIR = Path("/home/wzp568") / DOMAIN
# svare til  "occurrences_filtered_EUROPE_crop_list_fao_short.csv"
# men hedder bare occurences på hendrix

OCCURRENCE_FILENAME = (
    "occurrences.csv"
)

RANDOM_STATE = 42
MIN_SPECIES_COUNT = 10 # only used when testing localy


# ============================================================
# Arguments
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Create stratified GBIF train/val/test splits."
    )

    parser.add_argument(
        "--environment",
        choices=["local", "hendrix"],
        required=True,
        help="Select local Mac or Hendrix paths.",
    )

    return parser.parse_args()


# ============================================================
# Paths
# ============================================================

def get_paths(environment):
    if environment == "local":
        data_dir = LOCAL_DATA_DIR

        hierarchy_path = (
            data_dir
            / OCCURRENCE_FILENAME
        )

    else:
        data_dir = HENDRIX_DATA_DIR

        hierarchy_path = (
            data_dir / OCCURRENCE_FILENAME
        )

    prepared_data_path = data_dir / "prepared_data.csv"

    return data_dir, hierarchy_path, prepared_data_path


# ============================================================
# Plot species distribution
# ============================================================

def plot_distribution(train_df, val_df, test_df, data_dir):
    train_counts = train_df["species"].value_counts().sort_index()
    val_counts = val_df["species"].value_counts().sort_index()
    test_counts = test_df["species"].value_counts().sort_index()

    species = sorted(
        set(train_counts.index)
        | set(val_counts.index)
        | set(test_counts.index)
    )

    train_counts = train_counts.reindex(species, fill_value=0)
    val_counts = val_counts.reindex(species, fill_value=0)
    test_counts = test_counts.reindex(species, fill_value=0)

    x = range(len(species))

    plt.figure(figsize=(14, 6))

    plt.bar(
        x,
        train_counts,
        label="Train",
        color=COLOR_PALETTE[DOMAIN]["dark"],
        edgecolor="white",
        linewidth=1,
    )

    plt.bar(
        x,
        val_counts,
        bottom=train_counts,
        label="Val",
        color=COLOR_PALETTE[DOMAIN]["mid"],
        edgecolor="white",
        linewidth=1,
    )

    plt.bar(
        x,
        test_counts,
        bottom=train_counts + val_counts,
        label="Test",
        color=COLOR_PALETTE[DOMAIN]["light"],
        edgecolor="white",
        linewidth=1,
    )

    plt.xticks(x, species, rotation=90)
    plt.xlabel("Species")
    plt.ylabel("Number of occurrences")
    plt.title("Species distribution in train, val and test sets")
    plt.legend()

    plt.tight_layout()

    figure_path = data_dir / "species_distribution.png"

    plt.savefig(figure_path, dpi=300)
    plt.close()

    print(f"Saved distribution figure to: {figure_path}")


# ============================================================
# Main
# ============================================================

def main():
    args = parse_args()

    data_dir, hierarchy_path, prepared_data_path = (
        get_paths(args.environment)
    )

    train_path = data_dir / "train.csv"
    val_path = data_dir / "val.csv"
    test_path = data_dir / "test.csv"
    single_path = data_dir / "prepared_data_one_per_occurrence.csv"

    print(f"Environment: {args.environment}")
    print(f"Prepared data: {prepared_data_path}")
    print(f"Occurrence CSV: {hierarchy_path}")
    print(f"Output directory: {data_dir}")

    # Refuse to overwrite existing split files.
    output_paths = [
        train_path,
        val_path,
        test_path,
        single_path,
    ]

    existing = [path for path in output_paths if path.exists()]

    if existing:
        raise FileExistsError(
            "Output files already exist. Refusing to overwrite:\n"
            + "\n".join(str(path) for path in existing)
        )

    if not prepared_data_path.is_file():
        raise FileNotFoundError(
            f"Prepared data not found: {prepared_data_path}"
        )

    if not hierarchy_path.is_file():
        raise FileNotFoundError(
            f"Occurrence CSV not found: {hierarchy_path}"
        )

    # --------------------------------------------------------
    # Load prepared data
    # --------------------------------------------------------

    prepared_data_df = pd.read_csv(
        prepared_data_path,
        dtype={"gbifID": "string"},
    )

    # One image per occurrence, selected reproducibly.
    prepared_data_df = (
        prepared_data_df
        .groupby("gbifID", group_keys=False)
        .sample(n=1, random_state=RANDOM_STATE)
        .reset_index(drop=True)
    )

    # --------------------------------------------------------
    # Load species information
    # --------------------------------------------------------

    hierarchy_df = pd.read_csv(
        hierarchy_path,
        usecols=["gbifID", "species"],
        dtype={"gbifID": "string"},
    )

    if hierarchy_df["gbifID"].duplicated().any():
        raise ValueError(
            "Duplicate gbifID values in occurrence CSV."
        )

    print("Before merge: ", len(prepared_data_df))

    prepared_data_df = prepared_data_df.merge(
        hierarchy_df,
        on="gbifID",
        how="inner",
    )

    print("After merge: ", len(prepared_data_df))

    # --------------------------------------------------------
    # Filter species only for local testing
    # --------------------------------------------------------

    if args.environment == "local":
        species_counts = prepared_data_df["species"].value_counts()

        prepared_data_df = prepared_data_df[
            prepared_data_df["species"].isin(
                species_counts[
                    species_counts >= MIN_SPECIES_COUNT
                ].index
            )
        ].reset_index(drop=True)

        print(
            f"Local filtering: minimum {MIN_SPECIES_COUNT} "
            "observations per species"
        )

    else:
        print("Hendrix: no minimum species count filtering")

    # --------------------------------------------------------
    # Stratified train / test+val split (70/30)
    # --------------------------------------------------------

    splitter_train_test = StratifiedShuffleSplit(
        n_splits=1,
        test_size=0.3,
        random_state=RANDOM_STATE,
    )

    train_idx, test_val_idx = next(
        splitter_train_test.split(
            prepared_data_df,
            prepared_data_df["species"],
        )
    )

    train_df = (
        prepared_data_df
        .iloc[train_idx]
        .reset_index(drop=True)
    )

    test_val_df = (
        prepared_data_df
        .iloc[test_val_idx]
        .reset_index(drop=True)
    )

    # --------------------------------------------------------
    # Stratified validation / test split (15/15)
    # --------------------------------------------------------

    splitter_val_test = StratifiedShuffleSplit(
        n_splits=1,
        test_size=0.5,
        random_state=RANDOM_STATE,
    )

    val_idx, test_idx = next(
        splitter_val_test.split(
            test_val_df,
            test_val_df["species"],
        )
    )

    val_df = (
        test_val_df
        .iloc[val_idx]
        .reset_index(drop=True)
    )

    test_df = (
        test_val_df
        .iloc[test_idx]
        .reset_index(drop=True)
    )

    # --------------------------------------------------------
    # Sanity checks
    # --------------------------------------------------------

    assert train_df["gbifID"].is_unique
    assert val_df["gbifID"].is_unique
    assert test_df["gbifID"].is_unique

    train_ids = set(train_df["gbifID"])
    val_ids = set(val_df["gbifID"])
    test_ids = set(test_df["gbifID"])

    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)

    print(f"\nTotal samples: {len(prepared_data_df):,}")
    print(f"Train: {len(train_df):,}")
    print(f"Val:   {len(val_df):,}")
    print(f"Test:  {len(test_df):,}")
    print(
        f"Species: {prepared_data_df['species'].nunique():,}"
    )

    all_species = set(prepared_data_df["species"].unique())

    for name, split_df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        split_species = set(split_df["species"].unique())
        missing_species = all_species - split_species

        print(f"\n{name.capitalize()} species check:")
        print(f"  Total species: {len(split_species):,}")
        print(f"  Missing species: {len(missing_species):,}")

        if missing_species:
            print("  Missing:")
            for species in sorted(missing_species):
                print(f"    - {species}")

            raise ValueError(
                f"{name} split is missing "
                f"{len(missing_species)} species."
            )

        print("  All species are represented.")

    # --------------------------------------------------------
    # Save CSVs
    # --------------------------------------------------------

    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    test_df.to_csv(test_path, index=False)

    prepared_data_df.to_csv(
        single_path,
        index=False,
    )

    print("\nSaved split CSVs:")
    print(train_path)
    print(val_path)
    print(test_path)
    print(single_path)

    # --------------------------------------------------------
    # Plot distribution
    # --------------------------------------------------------

    plot_distribution(
        train_df,
        val_df,
        test_df,
        data_dir,
    )

    print("\nData split completed.")


if __name__ == "__main__":
    main()
