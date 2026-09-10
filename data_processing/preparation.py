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
    def prepare(self, ext: str) -> None:
        """Initializes the strategy's internal state."""
        pass

    @abstractmethod
    def sample(self, idx: int) -> tuple[torch.Tensor, Hierarchy, Bbox, str]:
        pass

    @abstractmethod
    def __len__(self) -> int:
        """Returns the length of the dataset."""
        pass

class CropAndWeedPreparationStrategy(PreparationStrategy):
    """
    Strategy for preparing crop and weed images.
    """
    def __init__(self, bbox_dir_path: str, image_dir_path: str, hierarchy_path:str):
        self.df = pd.DataFrame(columns=["image_path", "bbox_number", "hierarchy_id", "left", "top", "right", "bottom"])
        self.bbox_dir_path = bbox_dir_path
        self.image_dir_path = image_dir_path
        self.hierarchy_path = hierarchy_path

    def prepare(self,  ext: str, ) -> None:
        print(" er i prepare")

        search_path = os.path.join(self.image_dir_path, "**", ext)
        image_path_list = glob.glob(search_path, recursive=True)

        for image_path in image_path_list: 
            print(image_path)
            image_name = Path(os.path.basename(image_path)).stem

            bbox_file_path = os.path.join(self.bbox_dir_path, f"{image_name}.csv")
            try:
                with open(bbox_file_path, 'r', newline='') as f:
                    bbox_data_list = list(csv.reader(f))
                    print(f"Number of bbox for {image_name}: {len(bbox_data_list)}")
                    for i, bbox_data in enumerate(bbox_data_list):
                        if len(bbox_data) == 7:
                            left, top, right, bottom, label_id, _ , _ = map(int, bbox_data)
                            if label_id != 255:
                                self.df.loc[len(self.df)] = [image_path, i, label_id, left, top, right, bottom]
                        else:
                            print(f"Warning: Invalid bounding box data in {bbox_file_path}")
            except FileNotFoundError: 
                print(f"Warning: Bounding box file not found for {image_name} at {bbox_file_path}")
            except Exception as e:
                print(f"Error processing bounding box for {image_name}: {e}")
        
        self.df.to_csv("prepared_data.csv", index=False)

    def sample(self, idx: int) -> tuple[torch.Tensor, Hierarchy, Bbox, str]:
        """Samples an image and its corresponding hierarchy and bounding box."""
        image_path = self.df["image_path"].iloc[idx]
        label_id = self.df["hierarchy_id"].iloc[idx]
        image = Image.open(image_path).convert('RGB')
        left, top, right, bottom = self.df.loc[idx, ["left", "top", "right", "bottom"]].astype(int)
        return image, self.get_hierarchy(label_id), self.get_bbox(left, top, right, bottom), image_path
    
    def get_hierarchy(self, label_id: int) -> Hierarchy:
        # read csv in hierarchy_path
        hierarchy_df = pd.read_csv(self.hierarchy_path)

        hierarchy_row = hierarchy_df[hierarchy_df['scientific_label_id'] == label_id]

        if hierarchy_row.empty:
            raise ValueError(f"No hierarchy found for label_id {self.df.loc[label_id, 'hierarchy_id']}")
       
        return Hierarchy(
            kingdom=hierarchy_row["kingdom"], 
            phylum=hierarchy_row["phylum"], 
            class_=hierarchy_row["class"], 
            order=hierarchy_row["order"], 
            family=hierarchy_row["family"], 
            genus=hierarchy_row["genus"], 
            species=hierarchy_row["species"]
        )

    def get_bbox(self, left: int, top: int, right: int, bottom: int) -> Bbox:
        return Bbox(left=left, top=top, right=right, bottom=bottom)

    def __len__(self) -> int:
        """Returns the length of the dataset."""
        return len(self.df)
    

