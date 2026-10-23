
import argparse
import sys
from pathlib import Path
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[3]))

from modeling.data_processing.preparation import GBIFPreparationStrategy
from config import EXTERNAL_GBIF, HENDRIX_USERS
from modeling.data_processing.description import DatasetDescriber
from modeling.data_processing.datasets import GBIF


# ============================================================
# Configuration
# ============================================================

OCCURRENCE_FILENAME_LOCAL = (
    "occurrences.csv"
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
        choices=["plants", "insects"],
        required=True,
        help="Select dataset domain.",
    )


    return parser.parse_args()


# ============================================================
# Paths
# ============================================================


def get_paths(environment, domain):
    if environment == "local":
        data_dir = Path(EXTERNAL_GBIF) / domain
        LOCAL_IMAGE_ROOT = data_dir / "images"
        image_dir = LOCAL_IMAGE_ROOT

        hierarchy_path = (
            data_dir
            / OCCURRENCE_FILENAME_LOCAL
        )

    else:
        data_dir = Path("/home") / HENDRIX_USERS[domain] / domain

        image_dir = data_dir / "image_full_dataset"

        hierarchy_path = (
            data_dir / OCCURRENCE_FILENAME
        )

    prepared_data_path = data_dir / "prepared_data.csv"
    return image_dir, hierarchy_path, prepared_data_path



# ============================================================
# Main
# ============================================================

def main():
    args = parse_args()

    image_dir, hierarchy_path, prepared_data_path = (
        get_paths(args.environment, args.domain)
    )

    print(f"Environment: {args.environment}")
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

    full_df = pd.read_csv(prepared_data_path)

    full_describer = DatasetDescriber(
        df=full_df,
        hierarchy_df=strategy.hierarchy_df,
    )

    print("FULL DATASET")
    full_describer.describe()


if __name__ == "__main__":
    main()
