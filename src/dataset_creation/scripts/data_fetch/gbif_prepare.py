
import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[3]))

from modeling.data_processing.datasets import GBIF
from modeling.data_processing.preparation import GBIFPreparationStrategy
from config import EXTERNAL_GBIF


# ============================================================
# Configuration
# ============================================================

DOMAIN = "plants"

LOCAL_DATA_DIR = Path(EXTERNAL_GBIF) / DOMAIN
LOCAL_IMAGE_ROOT = Path(
    "/Users/sofiehavn/Desktop/hendrix/plants/test_1000_v2"
)

HENDRIX_DATA_DIR = Path("/home/gdx888/plants")
HENDRIX_IMAGE_ROOT = (
    HENDRIX_DATA_DIR / "image_full_dataset"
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

    return parser.parse_args()


# ============================================================
# Paths
# ============================================================


def get_paths(environment):
    if environment == "local":
        data_dir = LOCAL_DATA_DIR
        image_dir = LOCAL_IMAGE_ROOT

        hierarchy_path = (
            data_dir
            / "occurrences"
            / "second_filtering"
            / OCCURRENCE_FILENAME
        )

    else:
        data_dir = HENDRIX_DATA_DIR
        image_dir = HENDRIX_IMAGE_ROOT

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
        get_paths(args.environment)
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

    dataset = GBIF(strategy=strategy)

    mappings = dataset.strategy.get_label_mappings()
    counts = dataset.strategy.get_class_counts()

    print("\nClass counts:")
    print(counts)

    if "order" in counts:
        print("\nOrder counts:")
        print(counts["order"])

    print(
        f"\nPreparation completed: {prepared_data_path}"
    )


if __name__ == "__main__":
    main()
