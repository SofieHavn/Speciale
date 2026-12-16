import argparse
import sys
from pathlib import Path

PROJECT_SRC = Path(__file__).resolve().parents[2]
if str(PROJECT_SRC) not in sys.path:
    sys.path.insert(0, str(PROJECT_SRC))

from torchvision import models

from modeling.data_processing.preparation import GBIFPreparationStrategy
from modeling.models.consistency_aware import ConsistencyAware
from modeling.models.simple_hierarchical import SimpleHierarchical
from modeling.models.vanilla_single import VanillaSingle


def count_parameters(model):
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    return total, trainable


def main():
    parser = argparse.ArgumentParser(
        description="Count parameters for the vanilla single, simple hierarchical, and CA ResNet-50 models."
    )
    parser.add_argument(
        "--hierarchy-path",
        type=Path,
        required=True,
        help="GBIF occurrences.csv used for training, including the taxonomy columns.",
    )
    args = parser.parse_args()

    strategy = GBIFPreparationStrategy(
        image_dir_path="",
        hierarchy_path=str(args.hierarchy_path),
        prepared_data_path="",
    )
    class_counts = strategy.get_class_counts()
    print(f"Class counts (including <UNK>): {class_counts}")

    for name, model_class in (
        ("Vanilla single", VanillaSingle),
        ("Simple hierarchical", SimpleHierarchical),
        ("CA", ConsistencyAware),
    ):
        backbone = models.resnet50(weights=None)
        model = model_class(backbone, class_counts, feature_size=512)
        total, trainable = count_parameters(model)
        print(f"\n{name}")
        print(f"Total parameters: {total:,}")
        print(f"Trainable parameters: {trainable:,}")


if __name__ == "__main__":
    main()
