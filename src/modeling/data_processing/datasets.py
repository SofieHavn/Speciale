import torch 
from torch.utils.data import Dataset
from modeling.data_processing.preparation import PreparationStrategy
from abc import ABC
from PIL.Image import Image as PILImage

from modeling.entities.bbox import Bbox
from modeling.entities.hierarchy import Hierarchy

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

    def __len__(self):
        return len(self.dataset)    

    def __getitem__(self, idx):
        image, hierarchy, bbox, image_path = self.dataset[idx]

        if self.transform is not None:
            image = self.transform(image)

        targets = {
            "order": self.mappings["order"][hierarchy.order],
            "family": self.mappings["family"][hierarchy.family],
            "genus": self.mappings["genus"][hierarchy.genus],
            "species": self.mappings["species"][hierarchy.species],
        }

        return image, targets, image_path
