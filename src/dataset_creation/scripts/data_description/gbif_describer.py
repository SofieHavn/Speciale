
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

    full_describer = DatasetDescriber(dataset)

    print("FULL DATASET")
    full_describer.describe()

    sampled_df = pd.read_csv(sampled_prepared_data_path)
    split_dfs = {
        name: pd.read_csv(sampled_prepared_data_path.parent / f"{name}.csv")
        for name in ["train", "val", "test"]
    }

    sampled_describer = DatasetDescriber(
        dataset,
        splits=split_dfs,
        manifest_df=sampled_df,
    )
    print("\nSAMPLED DATASET")
    sampled_describer.describe()

    for name in ["train", "val", "test"]:
        ext = Path(name + ".csv")
        subset_df = pd.read_csv(sampled_prepared_data_path.parent / ext )

        subset_describer = DatasetDescriber(dataset, manifest_df=subset_df)
        print(f"\nSUBSET DATASET: {name}")
        subset_describer.describe()

if __name__ == "__main__":
    main()
