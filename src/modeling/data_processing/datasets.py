import torch 
from torch.utils.data import Dataset
from modeling.data_processing.preparation import PreparationStrategy
from abc import ABC
from PIL.Image import Image as PILImage

from modeling.entities.bbox import Bbox
from modeling.entities.hierarchy import Hierarchy
from modeling.data_processing.prepared_dataset import PreparedDataset


class AbstractDataset(Dataset, ABC):
    """
    
    """
    def __init__(self, strategy: PreparationStrategy, ext: str):
        self.strategy = strategy
        self.strategy.prepare(ext)

    def __len__(self) -> int:
        return len(self.strategy)

    def __getitem__(self, idx: int) -> tuple[PILImage, Hierarchy, Bbox | None, str]:
        return self.strategy.sample(idx)

class CropAndWeed(AbstractDataset):
    def __init__(self, strategy: PreparationStrategy):
        super().__init__(strategy, ext="*.jpg")

class Bjerge(AbstractDataset):
    def __init__(self, strategy: PreparationStrategy):
        super().__init__(strategy, ext="*.jpg")

class IP102(AbstractDataset):
    def __init__(self, strategy: PreparationStrategy):
        super().__init__(strategy, ext="*.jpg")

class GBIF(AbstractDataset):
    def __init__(self, strategy: PreparationStrategy):
        super().__init__(strategy, ext="*.jpg")

        
class HierarchicalTrainingDataset(Dataset):
    def __init__(self, dataset, mappings, transform=None):
        self.dataset = dataset
        self.mappings = mappings
        self.transform = transform

        # Normalize labels and ensure that every level has an <UNK> class.
        self.normalized_mappings = {}

        for level in ("order", "family", "genus", "species"):
            self.normalized_mappings[level] = {
                label.strip() if isinstance(label, str) else label: idx
                for label, idx in mappings[level].items()
            }

            if "<UNK>" not in self.normalized_mappings[level]:
                raise ValueError(
                    f"Missing <UNK> class in the {level} mapping."
                )

    def __len__(self):
        return len(self.dataset)    

    def __getitem__(self, idx):
        image, hierarchy, bbox, image_path = self.dataset[idx]

        if self.transform is not None:

            image = self.transform(image)

        targets = {}

        for level in ("order", "family", "genus", "species"):
            label = getattr(hierarchy, level)

            if isinstance(label, str):
                label = label.strip()

            # Unknown labels map to <UNK> at this level only.
            targets[level] = self.normalized_mappings[level].get(
                label,
                self.normalized_mappings[level]["<UNK>"],
            )

        return image, targets, {
            "image_path": image_path,
            "bbox": bbox,
        }
