import csv
from pathlib import Path

import pandas as pd
import torch
import glob
import os
from abc import ABC, abstractmethod
from PIL import Image

from entities.bbox import Bbox
from entities.hierarchy import Hierarchy

class PreparationStrategy(ABC):
    """
    Interface for data handling. 
    """
    @abstractmethod
    def prepare(self, image_dir_path: str, ext: str, hierarchy_path: str, bbox_dir_path: str) -> None:
        """Initializes the strategy's internal state."""
        pass

    @abstractmethod
    def sample(self, idx: int) -> tuple[torch.Tensor, Hierarchy, Bbox]:
        pass

    @abstractmethod
    def __len__(self) -> int:
        """Returns the length of the dataset."""
        pass

class CropAndWeedPreparationStrategy(PreparationStrategy):
    """
    Strategy for preparing crop and weed images.
    """
    def __init__(self):
        self.df = pd.DataFrame(columns=["image_path", "hierarchy_id", "left", "top", "right", "bottom"])
        self.hierarchy_path = None

    def prepare(self, image_dir_path: str, ext: str, hierarchy_path: str, bbox_dir_path: str) -> None:
        search_path = os.path.join(image_dir_path, "**", ext)
        self.df["image_path"] = glob.glob(search_path, recursive=True)

        for image_path in self.df["image_path"]:
            image_name = Path(os.path.basename(image_path)).stem

            bbox_file_path = os.path.join(bbox_dir_path, f"{image_name}.csv")
            if os.path.exists(bbox_file_path):
                with open(bbox_file_path, 'r', newline='') as f:
                    bbox_data = list(csv.reader(f))[0]
                    # todo læs flere billeder ind i dataframe hvis der er flere bounding boxes i csv filen
                    print(len(bbox_data))
                    if len(bbox_data) == 7:
                        left, top, right, bottom, label_id, _ , _ = map(int, bbox_data)
                        self.df.loc[self.df["image_path"] == image_path, ["left", "top", "right", "bottom"]] = [left, top, right, bottom]
                        self.df.loc[self.df["image_path"] == image_path, "hierarchy_id"] = label_id
                        print(f"Processed bounding box for {image_name}: left={left}, top={top}, right={right}, bottom={bottom}, label_id={label_id}")
                    else:
                        print(f"Warning: Invalid bounding box data in {bbox_file_path}")
            else:
                print(f"Warning: Bounding box file not found for {image_name} at {bbox_file_path}")

    def sample(self, idx: int) -> tuple[torch.Tensor, Hierarchy, Bbox]:
        """Samples an image and its corresponding hierarchy and bounding box."""
        image_path = self.df["image_path"].iloc[idx]
        image = Image.open(image_path).convert('RGB')
        left, top, right, bottom = self.df.loc[idx, ["left", "top", "right", "bottom"]].astype(int)
        return image, self.get_hierarchy(idx), self.get_bbox(left, top, right, bottom)


    def get_hierarchy(self, idx: int) -> Hierarchy:
       domain = "Plantae"
       kingdom = "Angiospermae"
       phylum = "Tracheophyta"
       class_ = "Magnoliopsida"
       order = "Solanales"
       family = "Solanaceae"
       genus = "Solanum"
       species = "tuberosum"
       return Hierarchy(domain=domain, kingdom=kingdom, phylum=phylum, class_=class_, order=order, family=family, genus=genus, species=species)

    def get_bbox(self, left: int, top: int, right: int, bottom: int) -> Bbox:
        return Bbox(left=left, top=top, right=right, bottom=bottom)

    def __len__(self) -> int:
        """Returns the length of the dataset."""
        return len(self.df)
    

