import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[3]))

from modeling.data_processing.datasets import CropAndWeed, GBIF
from modeling.data_processing.description import DatasetDescriber
from modeling.data_processing.preparation import (
    CropAndWeedPreparationStrategy,
    GBIFPreparationStrategy,
)
from modeling.utils import filter_unseen_species

from config import (
    HIERARCHY_PATH_CNW,
    PREPARED_DATA_NAME_CNW,
    IMAGE_DIR_PATH_CNW,
    BBOX_DIR_PATH_CNW,
    HENDRIX_USERS,
    LOCAL_USER_PATHS,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Describe bounding boxes and taxonomy for the CropAndWeed dataset."
    )

    parser.add_argument(
        "--environment",
        choices=["local", "hendrix"],
        default="hendrix",
        help="Environment used to locate the GBIF training data for filtering.",
    )
    parser.add_argument(
        "--filter-unseen",
        action="store_true",
        help="Filter to samples with known order/family/genus from the GBIF training set.",
    )
    parser.add_argument(
        "--image-dir",
        type=Path,
        default=Path(IMAGE_DIR_PATH_CNW),
        help="CropAndWeed image directory.",
    )

    parser.add_argument(
        "--bbox-dir",
        type=Path,
        default=Path(BBOX_DIR_PATH_CNW),
        help="CropAndWeed bounding box directory.",
    )

    parser.add_argument(
        "--hierarchy",
        type=Path,
        default=Path(HIERARCHY_PATH_CNW),
        help="CropAndWeed taxonomy CSV.",
    )

    parser.add_argument(
        "--prepared-data",
        type=Path,
        default=Path(PREPARED_DATA_NAME_CNW),
        help="Prepared CropAndWeed manifest CSV.",
    )

    parser.add_argument(
        "--size",
        type=int,
        default=224,
        help="Target image size for padding analysis.",
    )

    return parser.parse_args()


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
        raise FileNotFoundError(
            f"CropAndWeed hierarchy CSV not found: {args.hierarchy}"
        )

    if not args.prepared_data.is_file():
        raise FileNotFoundError(
            f"Prepared CropAndWeed CSV not found: {args.prepared_data}"
        )

    strategy = CropAndWeedPreparationStrategy(
        image_dir_path=str(args.image_dir),
        hierarchy_path=str(args.hierarchy),
        bbox_dir_path=str(args.bbox_dir),
    )

    dataset = CropAndWeed(strategy=strategy)

    if args.filter_unseen:
        gbif_image_dir, gbif_hierarchy, gbif_prepared_data = (
            _get_gbif_training_paths(args.environment, "plants")
        )
        gbif_strategy = GBIFPreparationStrategy(
            image_dir_path=str(gbif_image_dir),
            hierarchy_path=str(gbif_hierarchy),
            prepared_data_path=str(gbif_prepared_data),
        )
        GBIF(gbif_strategy)
        mappings = gbif_strategy.get_label_mappings()

        print("\nFiltering CropAndWeed with GBIF training set mappings...")
        filtered_indices = filter_unseen_species(dataset, mappings, "CropAndWeed")
        print(
            f"Describing {len(filtered_indices)} filtered samples "
            f"out of {len(dataset)} total.\n"
        )
        filtered_manifest = dataset.strategy.df.iloc[filtered_indices].copy()
        describer = DatasetDescriber(dataset, manifest_df=filtered_manifest)
    else:
        describer = DatasetDescriber(dataset)

    # General dataset statistics
    describer.describe()

    # CropAndWeed-specific bounding box statistics
    describer.bbox_padding_summary(size=224)


if __name__ == "__main__":
    main()