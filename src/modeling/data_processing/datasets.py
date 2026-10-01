import torch 
from torch.utils.data import Dataset
from src.modeling.data_processing.preparation import PreparationStrategy
from abc import ABC


from src.modeling.entities.bbox import Bbox
from src.modeling.entities.hierarchy import Hierarchy

class AbstractDataset(Dataset, ABC):
    """
    
    """
    def __init__(self, strategy: PreparationStrategy, ext: str):
        self.strategy = strategy
        self.strategy.prepare(ext)

    def __len__(self) -> int:
        return len(self.strategy)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, Hierarchy, Bbox | None, str]:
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