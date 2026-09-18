import csv
from pathlib import Path
import pandas as pd
import torch
import glob
import os
from abc import ABC, abstractmethod
from PIL import Image
from config import PREPARED_DATA_NAME_CNW, PREPARED_DATA_NAME_BJERGE, PREPARED_DATA_NAME_IP102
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
    def sample(self, idx: int) -> tuple[torch.Tensor, Hierarchy, Bbox | None, str]:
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
        search_path = os.path.join(self.image_dir_path, "**", ext)
        image_path_list = glob.glob(search_path, recursive=True)

        for image_path in image_path_list: 
            image_name = Path(os.path.basename(image_path)).stem

            bbox_file_path = os.path.join(self.bbox_dir_path, f"{image_name}.csv")
            try:
                with open(bbox_file_path, 'r', newline='') as f:
                    bbox_data_list = list(csv.reader(f))
                    for i, bbox_data in enumerate(bbox_data_list):
                        if len(bbox_data) == 7:
                            left, top, right, bottom, label_id, _ , _ = map(int, bbox_data)
                            if label_id > 57 and label_id < 255:
                                print(label_id)
                            if label_id != 255:
                                self.df.loc[len(self.df)] = [image_path, i, label_id, left, top, right, bottom]
                        else:
                            print(f"Warning: Invalid bounding box data in {bbox_file_path}")
            except FileNotFoundError: 
                print(f"Warning: Bounding box file not found for {image_name} at {bbox_file_path}")
            except Exception as e:
                print(f"Error processing bounding box for {image_name}: {e}")
        
        self.df.to_csv(PREPARED_DATA_NAME_CNW, index=False)

    def sample(self, idx: int) -> tuple[torch.Tensor, Hierarchy, Bbox | None, str]:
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
            raise ValueError(f"No hierarchy found for label_id {label_id}")

        row = hierarchy_row.iloc[0]

        return Hierarchy(
            kingdom=str(row["kingdom"]),
            phylum=str(row["phylum"]),
            class_=str(row["class"]),
            order=str(row["order"]),
            family=str(row["family"]),
            genus=str(row["genus"]),
            species=str(row["species"])
        )

    def get_bbox(self, left: int, top: int, right: int, bottom: int) -> Bbox:
        return Bbox(left=left, top=top, right=right, bottom=bottom)

    def __len__(self) -> int:
        """Returns the length of the dataset."""
        return len(self.df)
    
class BjergePreparationStrategy(PreparationStrategy):
    """
    Strategy for preparing crop and weed images.
    """
    def __init__(self, image_dir_path: str, hierarchy_path: str):
        self.df = pd.DataFrame(columns=["image_path", "species_name"])
        self.image_dir_path = image_dir_path
        self.hierarchy_path = hierarchy_path

    def prepare(self,  ext: str, ) -> None:
        print("kommer til prepare")
    
        search_path = os.path.join(self.image_dir_path, "**", ext)
        # get list of folders
        folder_list = [f for f in os.listdir(self.image_dir_path) if os.path.isdir(os.path.join(self.image_dir_path, f))]   
        print("kommer forbi folders list")

        for folder in folder_list:
            species = ' '.join(folder.split(" ")[2:])
            print(species)
            search_path = os.path.join(self.image_dir_path, folder)
            print("Files and Directories in '% s':" % search_path)
            
            image_files = []
            with os.scandir(search_path) as entries:
                for entry in entries:
                    if entry.is_file() and entry.name.endswith('.jpg'):
                        image_files.append(entry.path)

            for image_path in image_files:
                self.df.loc[len(self.df)] = [image_path, species]

        # for image_path in image_path_list: 
        #     image_name = Path(os.path.basename(image_path)).stem

        #     bbox_file_path = os.path.join(self.bbox_dir_path, f"{image_name}.csv")
        #     try:
        #         with open(bbox_file_path, 'r', newline='') as f:
        #             bbox_data_list = list(csv.reader(f))
        #             for i, bbox_data in enumerate(bbox_data_list):
        #                 if len(bbox_data) == 7:
        #                     left, top, right, bottom, label_id, _ , _ = map(int, bbox_data)
        #                     if label_id != 255:
        #                         self.df.loc[len(self.df)] = [image_path, i, label_id, left, top, right, bottom]
        #                 else:
        #                     print(f"Warning: Invalid bounding box data in {bbox_file_path}")
        #     except FileNotFoundError: 
        #         print(f"Warning: Bounding box file not found for {image_name} at {bbox_file_path}")
        #     except Exception as e:
        #         print(f"Error processing bounding box for {image_name}: {e}")
        
        self.df.to_csv(PREPARED_DATA_NAME_BJERGE, index=False)

    def sample(self, idx: int) -> tuple[torch.Tensor, Hierarchy, Bbox | None, str]:
        """Samples an image and its corresponding hierarchy and bounding box."""
        image_path = self.df["image_path"].iloc[idx]
        species_name = self.df["species_name"].iloc[idx]
        image = Image.open(image_path).convert('RGB')
        return image, self.get_hierarchy(species_name), None, image_path
    
    def get_hierarchy(self, species_name: str) -> Hierarchy:
        # read csv in hierarchy_path
        hierarchy_df = pd.read_csv(self.hierarchy_path)

        hierarchy_row = hierarchy_df[hierarchy_df['species'] == species_name]

        if hierarchy_row.empty:
            raise ValueError(f"No hierarchy found for species {species_name}")

        row = hierarchy_row.iloc[0]

        return Hierarchy(
            kingdom=str(row["kingdom"]),
            phylum=str(row["phylum"]),
            class_=str(row["class"]),
            order=str(row["order"]),
            family=str(row["family"]),
            genus=str(row["genus"]),
            species=str(row["species"])
        )

    def __len__(self) -> int:
        """Returns the length of the dataset."""
        return len(self.df)
    

class IP102PreparationStrategy(PreparationStrategy):
    """
    Strategy for preparing IP102 dataset images.
    """
    def __init__(self, image_dir_path: str, hierarchy_path: str):
        self.df = pd.DataFrame(columns=["image_path", "label_id"])
        self.image_dir_path = image_dir_path
        self.hierarchy_path = hierarchy_path
    
    def prepare(self,  ext: str, ) -> None:
        # List of labels that we have disregarded 
        labels_to_disregard = ['14','19','40','48','54']


        search_path = os.path.join(self.image_dir_path, "**", ext)
        # get list of folders
        folder_list = [f for f in os.listdir(self.image_dir_path) if 
                       os.path.isdir(os.path.join(self.image_dir_path, f))]   
        
        for folder in folder_list:
            if folder in labels_to_disregard:
                print(f"Disregarding label {folder}")
                continue
            label_id = folder 
            search_path = os.path.join(self.image_dir_path, folder)
            
            image_files = []
            with os.scandir(search_path) as entries:
                for entry in entries:
                    if entry.is_file() and entry.name.endswith('.jpg'):
                        image_files.append(entry.path)

            for image_path in image_files:
                self.df.loc[len(self.df)] = [image_path, label_id]
        self.df.to_csv(PREPARED_DATA_NAME_IP102, index=False)

    def sample(self, idx: int) -> tuple[torch.Tensor, Hierarchy, Bbox | None, str]:
        """Samples an image and its corresponding hierarchy and bounding box."""
        image_path = self.df["image_path"].iloc[idx]
        label_id = self.df["label_id"].iloc[idx]
        image = Image.open(image_path).convert('RGB')
        return image, self.get_hierarchy(label_id), None, image_path



    def get_hierarchy(self, label_id: str) -> Hierarchy:
        # read csv in hierarchy_path
        hierarchy_df = pd.read_csv(self.hierarchy_path)

        hierarchy_row = hierarchy_df[hierarchy_df['label_id'] == label_id]

        if hierarchy_row.empty:
            raise ValueError(f"No hierarchy found for label_id {label_id}")

        row = hierarchy_row.iloc[0]

        return Hierarchy(
            kingdom=str(row["kingdom"]),
            phylum=str(row["phylum"]),
            class_=str(row["class"]),
            order=str(row["order"]),
            family=str(row["family"]),
            genus=str(row["genus"]),
            species=str(row["species"])
        )

    def __len__(self) -> int:
        """Returns the length of the dataset."""
        return len(self.df)







