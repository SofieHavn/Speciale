import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[3]))

from modeling.data_processing.datasets import CropAndWeed
from modeling.data_processing.description import DatasetDescriber
from modeling.data_processing.preparation import CropAndWeedPreparationStrategy

from config import (
    HIERARCHY_PATH_CNW,
    PREPARED_DATA_NAME_CNW,
    IMAGE_DIR_PATH_CNW,
    BBOX_DIR_PATH_CNW,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Describe bounding boxes and taxonomy for the CropAndWeed dataset."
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

    describer = DatasetDescriber(dataset)

    # General dataset statistics
    describer.describe()

    # CropAndWeed-specific bounding box statistics
    describer.bbox_padding_summary(size=args.size)


if __name__ == "__main__":
    main()