import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[3]))

from modeling.data_processing.datasets import IP102
from modeling.data_processing.description import DatasetDescriber
from modeling.data_processing.preparation import IP102PreparationStrategy
from config import EXTERNAL_DRIVE
# changing name

PROJECT_ROOT = Path(__file__).resolve().parents[4]
HENDRIX_IP102_DIR = Path("/home/wzp568/ip102")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Describe image dimensions and taxonomy for the IP102 dataset."
    )
    parser.add_argument(
        "--environment",
        choices=["local", "hendrix"],
        default="local",
        help="Use local default paths or hendrix paths.",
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
        help="IP102 taxonomy CSV.",
    )
    parser.add_argument(
        "--prepared-data",
        type=Path,
        default=None,
        help="Prepared IP102 manifest CSV to read (or create if absent).",
    )

    args = parser.parse_args()

    if args.environment == "hendrix":
        default_hierarchy = HENDRIX_IP102_DIR / "IP102_hierarchy_all_matches.csv"
        default_prepared_data = HENDRIX_IP102_DIR / "IP102_prepared_test.csv"
    else:
        default_hierarchy = (
            Path(EXTERNAL_DRIVE) / "ip102" / "IP102" / "IP102_hierarchy_all_matches.csv"
        )
        default_prepared_data = (
            Path(EXTERNAL_DRIVE) / "ip102" / "IP102" / "IP102_prepared_test.csv"
        )

    if args.hierarchy is None:
        args.hierarchy = default_hierarchy
    if args.prepared_data is None:
        args.prepared_data = default_prepared_data

    return args


def main():
    args = parse_args()
    if not args.hierarchy.is_file():
        raise FileNotFoundError(f"IP102 hierarchy CSV not found: {args.hierarchy}")

    strategy = IP102PreparationStrategy(
        image_dir_path=args.image_dir,
        hierarchy_path=str(args.hierarchy),
        prepared_data_path=args.prepared_data,
    )
    dataset = IP102(strategy=strategy)
    DatasetDescriber(dataset).describe()


if __name__ == "__main__":
    main()
