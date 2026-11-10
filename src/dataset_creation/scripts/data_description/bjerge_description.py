import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[3]))

from modeling.data_processing.datasets import Bjerge
from modeling.data_processing.description import DatasetDescriber
from modeling.data_processing.preparation import BjergePreparationStrategy
from config import EXTERNAL_DRIVE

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
    DatasetDescriber(dataset).describe()


if __name__ == "__main__":
    main()
