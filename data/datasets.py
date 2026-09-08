import struct
import torch 
from torch.utils.data import Dataset
from data.preprocessing import PreprocessingStrategy
from abc import ABC

from entities.bbox import Bbox
from entities.hierarchy import Hierarchy

class AbstractDataset(Dataset, ABC):
    """
    
    """
    def __init__(self, root_dir: str, strategy: PreprocessingStrategy, ext: str):
        self.strategy = strategy
        self.strategy.prepare(root_dir, ext)

    def __len__(self) -> int:
        return len(self.strategy)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, Hierarchy, Bbox]:
        return self.strategy.sample(idx)


class CropAndWeed(AbstractDataset):
    def __init__(self, root_dir: str, strategy: PreprocessingStrategy):
        super().__init__(root_dir, strategy, ext="*.jpg")