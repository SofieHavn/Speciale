
import argparse
import sys
from pathlib import Path
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[3]))

from modeling.data_processing.preparation import GBIFPreparationStrategy
from config import EXTERNAL_GBIF
from modeling.data_processing.description import DatasetDescriber
from modeling.data_processing.datasets import GBIF


# ============================================================
# Configuration
# ============================================================

OCCURRENCE_FILENAME_LOCAL = (
    "occurrences.csv"
)

SAMPLED_PREPARED_DATA = (
    "prepared_data_one_per_occurrence.csv"
)

# er generet som occuence_filteret_EUROPE_crop_lsit_fao_short.csv
# men hedder bare occurrences.csv paa hendrix
OCCURRENCE_FILENAME = (
    "occurrences.csv"
)


# ============================================================
# Arguments
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Prepare GBIF data for local or Hendrix."
    )

    parser.add_argument(
        "--environment",
        choices=["local", "hendrix"],
        required=True,
        help="Select local Mac or Hendrix paths.",
    )
    parser.add_argument(
        "--domain",
        choices=["insects", "plants"],
        default="insects",
        help="Select the GBIF domain (default: insects).",
    )

    return parser.parse_args()


# ============================================================
# Paths
# ============================================================


def get_paths(environment, domain):
    local_data_dir = Path(EXTERNAL_GBIF) / domain
    hendrix_user = {"insects": "wzp568", "plants": "gdx888"}[domain]
    hendrix_data_dir = Path("/home") / hendrix_user / domain

    if environment == "local":
        data_dir = local_data_dir
        image_dir = data_dir / "images"

        hierarchy_path = (
            data_dir
            / OCCURRENCE_FILENAME_LOCAL
        )

    else:
        data_dir = hendrix_data_dir
        image_dir = data_dir / "image_full_dataset"

        hierarchy_path = (
            data_dir / OCCURRENCE_FILENAME
        )

    prepared_data_path = data_dir / "prepared_data.csv"
    sampled_prepared_data_path = data_dir / SAMPLED_PREPARED_DATA

    return image_dir, hierarchy_path, prepared_data_path, sampled_prepared_data_path


def _path_exists(path):
    return pd.notna(path) and Path(str(path)).is_file()


def _normalized_gbif_ids(values):
    return (
        pd.to_numeric(values, errors="coerce")
        .astype("Int64")
        .astype("string")
    )


def _print_sampled_path_diagnostics(full_df, sampled_df, image_dir):
    for dataframe_name, dataframe in (
        ("Full", full_df),
        ("Sampled", sampled_df),
    ):
        missing_columns = {"gbifID", "image_path"} - set(dataframe.columns)
        if missing_columns:
            raise ValueError(
                f"{dataframe_name} manifest is missing columns: "
                f"{sorted(missing_columns)}"
            )

    full_exists = full_df["image_path"].map(_path_exists)
    sampled_exists = sampled_df["image_path"].map(_path_exists)
    full_ids = _normalized_gbif_ids(full_df["gbifID"])
    sampled_ids = _normalized_gbif_ids(sampled_df["gbifID"])

    full_id_summary = (
        pd.DataFrame({
            "_gbifID": full_ids,
            "full_path_exists": full_exists,
        })
        .dropna(subset=["_gbifID"])
        .groupby("_gbifID")
        .agg(
            full_rows=("full_path_exists", "size"),
            existing_full_paths=("full_path_exists", "sum"),
        )
    )
    exact_path_matches = sampled_df["image_path"].isin(full_df["image_path"])
    diagnostics = pd.DataFrame({
        "_gbifID": sampled_ids,
        "sample_path_exists": sampled_exists,
        "path_in_full_manifest": exact_path_matches,
    }).merge(
        full_id_summary,
        left_on="_gbifID",
        right_index=True,
        how="left",
    )
    missing_samples = ~diagnostics["sample_path_exists"]
    existing_alternatives = diagnostics["existing_full_paths"].fillna(0)

    print("\n=== Original Sampled Source-Path Diagnostics ===")
    print(
        "These are pre-move image paths; their absence does not mean the "
        "images are absent from split_images."
    )
    print(f"Current working directory: {Path.cwd()}")
    print(f"Image directory exists: {image_dir.is_dir()} ({image_dir})")
    print(
        f"Full manifest paths found: {int(full_exists.sum()):,} / "
        f"{len(full_df):,}"
    )
    print(
        f"Original sampled source paths found: {int(sampled_exists.sum()):,} / "
        f"{len(sampled_df):,}"
    )
    print(
        "Original sampled paths exactly present in full manifest: "
        f"{int(exact_path_matches.sum()):,} / {len(sampled_df):,}"
    )
    print(
        "Original sampled IDs present in full manifest: "
        f"{int(diagnostics['full_rows'].notna().sum()):,} / "
        f"{len(sampled_df):,}"
    )
    print(
        "Missing original paths whose GBIF ID has another existing full-manifest "
        f"path: {int((missing_samples & (existing_alternatives > 0)).sum()):,}"
    )
    print(
        "Missing original paths whose GBIF ID has no existing full-manifest "
        f"path: {int((missing_samples & (existing_alternatives == 0)).sum()):,}"
    )

    example_rows = diagnostics.loc[missing_samples].head(5)
    example_ids = set(example_rows["_gbifID"].dropna())
    matching_full_rows = full_df.loc[full_ids.isin(example_ids)].copy()
    matching_full_rows["_gbifID"] = full_ids.loc[matching_full_rows.index]
    matching_full_rows["_path_exists"] = full_exists.loc[
        matching_full_rows.index
    ]
    full_examples_by_id = {
        gbif_id: rows
        for gbif_id, rows in matching_full_rows.groupby("_gbifID", sort=False)
    }

    print("First missing sampled-path examples:")
    for sample_index, row in example_rows.iterrows():
        path = Path(str(sampled_df.at[sample_index, "image_path"]))
        gbif_id = row["_gbifID"]
        full_rows = full_examples_by_id.get(gbif_id)
        alternatives = (
            full_rows.loc[full_rows["_path_exists"], "image_path"].head(2)
            if full_rows is not None
            else pd.Series(dtype="object")
        )
        print(
            f"  gbifID={gbif_id}, path={path}, "
            f"absolute={path.is_absolute()}, parent_exists={path.parent.is_dir()}, "
            f"resolved={path.resolve()}"
        )
        print(
            f"    exact_path_in_full={bool(row['path_in_full_manifest'])}, "
            f"full_rows_for_id={int(row['full_rows']) if pd.notna(row['full_rows']) else 0}, "
            f"existing_full_paths_for_id={int(row['existing_full_paths']) if pd.notna(row['existing_full_paths']) else 0}"
        )
        for alternate_path in alternatives:
            print(f"    existing alternate: {alternate_path}")


def _load_moved_splits(data_dir):
    split_dfs = {}
    for split_name in ("train", "val", "test"):
        split_path = data_dir / f"{split_name}_moved.csv"
        if not split_path.is_file():
            raise FileNotFoundError(
                f"Moved split manifest not found: {split_path}"
            )
        split_df = pd.read_csv(split_path)
        missing_columns = {"gbifID", "image_path"} - set(split_df.columns)
        if missing_columns:
            raise ValueError(
                f"Moved split manifest {split_path} is missing columns: "
                f"{sorted(missing_columns)}"
            )
        split_dfs[split_name] = split_df
        print(f"Loaded {split_path}: {len(split_df):,} rows")
    return split_dfs


def _print_moved_split_diagnostics(source_sampled_df, split_dfs, data_dir):
    sampled_ids = _normalized_gbif_ids(source_sampled_df["gbifID"])
    split_ids = []
    combined_rows = 0

    print("\n=== Moved Sampled-Split Diagnostics ===")
    for split_name, split_df in split_dfs.items():
        exists = split_df["image_path"].map(_path_exists)
        split_ids.append(_normalized_gbif_ids(split_df["gbifID"]))
        combined_rows += len(split_df)

        split_root = (data_dir / "split_images" / split_name).resolve()
        paths_in_split = split_df["image_path"].map(
            lambda path: (
                pd.notna(path)
                and Path(str(path)).resolve().is_relative_to(split_root)
            )
        )
        print(
            f"{split_name}: {int(exists.sum()):,} / {len(split_df):,} "
            f"paths exist; {int(paths_in_split.sum()):,} are under {split_root}"
        )

        missing_rows = split_df.loc[~exists].head(3)
        for row in missing_rows.itertuples(index=False):
            print(
                f"  missing moved file: gbifID={row.gbifID}, "
                f"path={row.image_path}"
            )

    combined_ids = pd.concat(split_ids, ignore_index=True).dropna()
    sampled_id_set = set(sampled_ids.dropna())
    combined_id_set = set(combined_ids)
    print(f"Combined moved split rows: {combined_rows:,}")
    print(
        "One-per-occurrence IDs represented in moved splits: "
        f"{len(sampled_id_set & combined_id_set):,} / "
        f"{len(sampled_id_set):,}"
    )
    print(
        "Moved split IDs not in one-per-occurrence manifest: "
        f"{len(combined_id_set - sampled_id_set):,}"
    )



# ============================================================
# Main
# ============================================================

def main():
    args = parse_args()

    image_dir, hierarchy_path, prepared_data_path, sampled_prepared_data_path = (
        get_paths(args.environment, args.domain)
    )

    print(f"Environment: {args.environment}")
    print(f"Domain: {args.domain}")
    print(f"Image directory: {image_dir}")
    print(f"Occurrence CSV: {hierarchy_path}")
    print(f"Output CSV: {prepared_data_path}")

    if not image_dir.is_dir():
        raise FileNotFoundError(
            f"Image directory not found: {image_dir}"
        )

    if not hierarchy_path.is_file():
        raise FileNotFoundError(
            f"Occurrence CSV not found: {hierarchy_path}"
        )

    # Ensure the output directory exists.
    prepared_data_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    strategy = GBIFPreparationStrategy(
        image_dir_path=str(image_dir),
        hierarchy_path=str(hierarchy_path),
        prepared_data_path=str(prepared_data_path),
    )

    dataset = GBIF(strategy)

    print(
        f"\nPreparation completed: {prepared_data_path}"
    )

    sampled_df = pd.read_csv(sampled_prepared_data_path)
    _print_sampled_path_diagnostics(
        dataset.strategy.df,
        sampled_df,
        image_dir,
    )
    split_dfs = _load_moved_splits(sampled_prepared_data_path.parent)
    _print_moved_split_diagnostics(
        sampled_df,
        split_dfs,
        sampled_prepared_data_path.parent,
    )
    sampled_moved_df = pd.concat(split_dfs.values(), ignore_index=True)

    full_describer = DatasetDescriber(dataset)

    sampled_describer = DatasetDescriber(
        dataset,
        splits=split_dfs,
        manifest_df=sampled_moved_df,
    )
    print("\nSAMPLED DATASET (combined moved train/val/test manifests)")
    sampled_describer.describe()

    for name, subset_df in split_dfs.items():
        subset_describer = DatasetDescriber(dataset, manifest_df=subset_df)
        print(f"\nSUBSET DATASET: {name}")
        subset_describer.describe()

    print("\nFULL DATASET")
    full_describer.describe()

if __name__ == "__main__":
    main()
