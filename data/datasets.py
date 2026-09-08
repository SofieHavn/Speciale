import torch 
from torch.utils.data import Dataset
from data.preparation import PreparationStrategy
from abc import ABC

from entities.bbox import Bbox
from entities.hierarchy import Hierarchy

class AbstractDataset(Dataset, ABC):
    """
    
    """

    def __init__(self, image_dir_path: str, bbox_dir_path: str, hierarchy_path: str, strategy: PreparationStrategy, ext: str):
        self.strategy = strategy
        self.strategy.prepare(image_dir_path, ext, hierarchy_path, bbox_dir_path)

    def __len__(self) -> int:
        return len(self.strategy)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, Hierarchy, Bbox]:
        return self.strategy.sample(idx)

class CropAndWeed(AbstractDataset):
    def __init__(self, image_dir_path: str, bbox_dir_path: str, hierarchy_path: str, strategy: PreparationStrategy):
        super().__init__(image_dir_path, bbox_dir_path, hierarchy_path, strategy, ext="*.jpg")