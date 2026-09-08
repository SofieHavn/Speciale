import torch
import numpy as np
import random
import glob
import os
import torchvision.transforms as transforms
import torchvision.transforms.functional as transformsF
from abc import ABC, abstractmethod
from PIL import Image

from data.datasets import Bbox, Hierarchy

class PreprocessingStrategy(ABC):
    """
    Interface for data handling. 
    """
    @abstractmethod
    def prepare(self, root_dir: str, ext: str) -> None:
        """Initializes the strategy's internal state."""
        pass

    @abstractmethod
    def sample(self, idx: int) -> tuple[torch.Tensor, Hierarchy, Bbox]:
        pass

    @abstractmethod
    def __len__(self) -> int:
        """Returns the length of the dataset."""
        pass