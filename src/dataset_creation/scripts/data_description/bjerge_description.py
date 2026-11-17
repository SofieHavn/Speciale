import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[3]))

from modeling.data_processing.datasets import Bjerge, GBIF
from modeling.data_processing.description import DatasetDescriber
from modeling.data_processing.preparation import (
    BjergePreparationStrategy,
    GBIFPreparationStrategy,
)
from modeling.utils import filter_unseen_species
from config import EXTERNAL_DRIVE, HENDRIX_USERS, LOCAL_USER_PATHS

HENDRIX_BJERGE_DIR = Path("/home/wzp568/bjerge")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Describe image dimensions and taxonomy for the Bjerge dataset."
    )
    parser.add_argument(
        "--environment",
        choices=["local", "hendrix"],
        default="local",
        help="Use local default paths or hendrix paths.",
    )
    parser.add_argument(
        "--domain",
        choices=["plants", "insects"],
        default="insects",
        help="Dataset domain for loading GBIF mappings.",
    )
    parser.add_argument(
        "--image-dir",
        type=Path,
        default=None,
        help="Image directory used only if the prepared CSV is absent or empty.",
    )
    parser.add_argument(
        "--hierarchy",
        type=Path,
        default=None,
        help="Bjerge taxonomy CSV.",
    )

    parser.add_argument(
        "--prepared-data",
        type=Path,
        default=None,
        help="Prepared Bjerge manifest CSV to read (or create if absent).",
    )

    parser.add_argument(
        "--filter-unseen",
        action="store_true",
        help="Filter to only samples with known order/family/genus from GBIF training set.",
    )

    args = parser.parse_args()

    if args.environment == "hendrix":
        default_hierarchy = HENDRIX_BJERGE_DIR / "bjerge2023_hierarchy_label.csv"
        default_prepared_data = HENDRIX_BJERGE_DIR / "prepared_data_bjerge_ni_test.csv"
    else:
        default_hierarchy = (
            Path(EXTERNAL_DRIVE)
            / "bjerge"
            / "hierarchicalTest"
            / "bjerge2023_hierarchy_label.csv"
        )
        default_prepared_data = (
            Path(EXTERNAL_DRIVE)
            / "bjerge"
            / "hierarchicalTest"
            / "prepared_data_bjerge_ni_test.csv"
        )

    if args.hierarchy is None:
        args.hierarchy = default_hierarchy
    if args.prepared_data is None:
        args.prepared_data = default_prepared_data

    return args


def _get_gbif_training_paths(environment, domain):
    """Return the GBIF training paths used by the training runner."""
    if environment == "hendrix":
        user = HENDRIX_USERS[domain]
        data_dir = Path("/home") / user / domain
    else:
        data_dir = Path(LOCAL_USER_PATHS[domain])

    return (
        data_dir / "split_images" / "train",
        data_dir / "occurrences.csv",
        data_dir / "train_moved.csv",
    )


def main():
    args = parse_args()
    if not args.hierarchy.is_file():
        raise FileNotFoundError(f"Bjerge hierarchy CSV not found: {args.hierarchy}")

    strategy = BjergePreparationStrategy(
        image_dir_path=args.image_dir,
        hierarchy_path=str(args.hierarchy),
        prepared_data_path=args.prepared_data,
    )
    dataset = Bjerge(strategy=strategy)

    if args.filter_unseen:
        # Load GBIF training data mappings to filter Bjerge
        gbif_image_dir, gbif_hierarchy, gbif_prepared_data = (
            _get_gbif_training_paths(args.environment, args.domain)
        )
        gbif_strategy = GBIFPreparationStrategy(
            image_dir_path=str(gbif_image_dir),
            hierarchy_path=str(gbif_hierarchy),
            prepared_data_path=str(gbif_prepared_data),
        )
        GBIF(gbif_strategy)
        mappings = gbif_strategy.get_label_mappings()

        print("\nFiltering Bjerge with GBIF training set mappings...")
        filtered_indices = filter_unseen_species(dataset, mappings, "Bjerge")

        print(
            f"Describing {len(filtered_indices)} filtered samples "
            f"out of {len(dataset)} total.\n"
        )

        filtered_manifest = dataset.strategy.df.iloc[filtered_indices].copy()
        DatasetDescriber(dataset, manifest_df=filtered_manifest).describe()
    else:
        DatasetDescriber(dataset).describe()


if __name__ == "__main__":
    main()
