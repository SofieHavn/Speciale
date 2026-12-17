from __future__ import annotations

import csv
from pathlib import Path
import pandas as pd
import torch
import glob
import os
from abc import ABC, abstractmethod
from PIL import Image, ImageOps
from PIL.Image import Image as PILImage
from config import PREPARED_DATA_NAME_CNW, PREPARED_DATA_NAME_BJERGE, PREPARED_DATA_NAME_IP102
from modeling.entities.bbox import Bbox
from modeling.entities.hierarchy import Hierarchy
import numpy as np
import hashlib
import time
import json


class PreparationStrategy(ABC):
    """
    Interface for data handling. 
    """
    @abstractmethod
    def prepare(self, ext: str) -> None:
        """Initializes the strategy's internal state."""
        pass

    @abstractmethod
    def sample(self, idx: int) -> tuple[PILImage, Hierarchy, Bbox | None, str]:
        pass

    @abstractmethod
    def __len__(self) -> int:
        """Returns the length of the dataset."""
        pass

    @abstractmethod
    def get_label_mappings(self) -> dict:
        """Returns the label names to int mappings."""
        pass

    @abstractmethod
    def get_class_counts(self) -> dict:
        """Returns the number of classes for each level."""
        pass

    def _pad_image(self, image: PILImage, bbox: Bbox | None = None, target_size: int = 224, use_imagenet_mean = True) -> PILImage:
        return image

    @staticmethod
    def _open_image_with_retry(
        image_path: str, attempts: int = 5, base_delay: float = 1.0
    ) -> PILImage:
        """Opens an image, retrying transient filesystem errors (e.g. NFS hiccups)."""
        last_error: OSError | None = None
        for attempt in range(attempts):
            try:
                return Image.open(image_path).convert("RGB")
            except OSError as error:
                last_error = error
                delay = base_delay * (attempt + 1)
                print(
                    f"{type(error).__name__} opening {image_path}; "
                    f"retrying in {delay:.1f}s (attempt {attempt + 1}/{attempts})",
                    flush=True,
                )
                time.sleep(delay)

        if not os.path.exists(image_path):
            raise FileNotFoundError(
                f"Image still missing after {attempts} attempts: {image_path}"
            ) from last_error
        assert last_error is not None
        raise last_error

    @staticmethod
    def _resize_and_crop_image(image: PILImage, target_size: int = 224) -> PILImage:
        width, height = image.size
        if min(width, height) >= target_size:
            return image

        if width < height:
            new_width = target_size
            new_height = int(target_size * height / width)
        else:
            new_height = target_size
            new_width = int(target_size * width / height)

        resized_image = image.resize(
            (new_width, new_height),
            Image.Resampling.LANCZOS,
        )
        left = (new_width - target_size) // 2
        top = (new_height - target_size) // 2
        return resized_image.crop(
            (left, top, left + target_size, top + target_size)
        )

    def _filter_undersized_images(
        self,
        target_size: int = 224,
        bbox_columns: tuple[str, str, str, str] | None = None,
    ) -> None:
        if getattr(self, "transform_strategy", "pad") != "discard" or self.df.empty:
            return

        keep_rows = []
        for row_index, row in self.df.iterrows():
            with Image.open(row["image_path"]) as image:
                if bbox_columns is not None:
                    left, top, right, bottom = (
                        int(row[column]) for column in bbox_columns
                    )
                    image = image.crop((left, top, right, bottom))
                if min(image.size) >= target_size:
                    keep_rows.append(row_index)

        discarded_count = len(self.df) - len(keep_rows)
        self.df = self.df.loc[keep_rows].reset_index(drop=True)
        print(
            f"{type(self).__name__} discard strategy: discarded "
            f"{discarded_count} image(s) smaller than {target_size}px "
            f"on the short side; kept {len(self.df)}.",
            flush=True,
        )



class CropAndWeedPreparationStrategy(PreparationStrategy):
    """
    Strategy for preparing crop and weed images.
    """
    def __init__(
        self,
        bbox_dir_path: str,
        image_dir_path: str,
        hierarchy_path: str,
        imagenet_pretrained: bool = True,
        transform_strategy: str = "pad",
        save_prepared_data: bool = True,
    ):
        self.df = pd.DataFrame(columns=["image_path", "bbox_number", "hierarchy_id", "left", "top", "right", "bottom"])
        self.bbox_dir_path = bbox_dir_path
        self.image_dir_path = image_dir_path
        self.hierarchy_path = hierarchy_path
        self.imagenet_pretrained = imagenet_pretrained
        self.save_prepared_data = save_prepared_data
        if transform_strategy not in {"pad", "resize_and_crop", "discard"}:
            raise ValueError(
                "transform_strategy must be 'pad', 'resize_and_crop', or 'discard'"
            )
        self.transform_strategy = transform_strategy
        self.levels = ["order", "family", "genus", "species"]
        self.hierarchy_df = pd.read_csv(
                    self.hierarchy_path,
                    dtype={"scientific_label_id": int}
                ).set_index("scientific_label_id")

    def prepare(self,  ext: str, ) -> None:
        search_path = os.path.join(self.image_dir_path, "**", ext)
        image_path_list = glob.glob(search_path, recursive=True)

        rows = []
        for image_path in image_path_list: 
            image_name = Path(os.path.basename(image_path)).stem

            bbox_file_path = os.path.join(self.bbox_dir_path, f"{image_name}.csv")
            try:
                with open(bbox_file_path, 'r', newline='') as f:
                    bbox_data_list = list(csv.reader(f))
                    for i, bbox_data in enumerate(bbox_data_list):
                        if len(bbox_data) == 7:
                            left, top, right, bottom, label_id, _ , _ = map(int, bbox_data)
                            #todo er det vigtigt?
                            # if label_id > 57 and label_id < 255:
                            #     print(label_id)
                            if label_id != 255:
                                rows.append({"image_path": image_path, "bbox_number": i, "hierarchy_id": label_id, "left": left, "top": top, "right": right, "bottom": bottom})
                        else:
                            print(f"Warning: Invalid bounding box data in {bbox_file_path}")
            except FileNotFoundError: 
                print(f"Warning: Bounding box file not found for {image_name} at {bbox_file_path}")
            except Exception as e:
                print(f"Error processing bounding box for {image_name}: {e}")

        self.df = pd.DataFrame(rows)
        if self.save_prepared_data:
            self.df.to_csv(PREPARED_DATA_NAME_CNW, index=False)
        self._filter_undersized_images(
            bbox_columns=("left", "top", "right", "bottom")
        )


    @staticmethod
    def _pad_image(
        image: PILImage,
        bbox: Bbox | None = None,
        target_size: int = 224,
        use_imagenet_mean: bool = True,
    ) -> PILImage:

        # Crop around bounding box if provided
        if bbox is not None:
            image = image.crop((bbox.left, bbox.top, bbox.right, bbox.bottom))

        width, height = image.size

        # Larger images are handled by training transforms
        if width > target_size or height > target_size:
            return image

        # Calculate padding
        delta_w = max(0, target_size - width)
        delta_h = max(0, target_size - height)

        padding = (
            delta_w // 2,
            delta_h // 2,
            delta_w - delta_w // 2,
            delta_h - delta_h // 2,
        )

        # Choose padding color
        fill_color = (124, 116, 104) if use_imagenet_mean else (0, 0, 0)

        return ImageOps.expand(image, border=padding, fill=fill_color)

    def prepare_image(self, image: PILImage, bbox: Bbox) -> PILImage:
        if self.transform_strategy == "pad":
            return self._pad_image(
                image,
                bbox,
                use_imagenet_mean=self.imagenet_pretrained,
            )

        cropped_image = image.crop((bbox.left, bbox.top, bbox.right, bbox.bottom))
        if self.transform_strategy == "resize_and_crop":
            return self._resize_and_crop_image(cropped_image, target_size=224)
        if self.transform_strategy == "discard":
            if min(cropped_image.size) < 224:
                raise ValueError(
                    "Discard strategy received an undersized bounding-box crop "
                    "that should have been filtered during prepare()."
                )
            return cropped_image
        raise ValueError(f"Unknown transform strategy: {self.transform_strategy}")

    def sample(self, idx: int) -> tuple[PILImage, Hierarchy, Bbox | None, str]:
        """Samples an image and its corresponding hierarchy and bounding box."""
        image_path = self.df["image_path"].iloc[idx]
        label_id = self.df["hierarchy_id"].iloc[idx]
        image = self._open_image_with_retry(image_path)
        bbox = self.df.loc[
            idx, ["left", "top", "right", "bottom"]
        ].to_numpy(dtype=int)
        left, top, right, bottom = bbox
        bbox = Bbox(left=left, top=top, right=right, bottom=bottom)
        # Crop image using bounding box
        #cropped_image = image.crop((left, top, right, bottom))
        cropped_image = self.prepare_image(image, bbox)

        return cropped_image, self.get_hierarchy(label_id), self.get_bbox(left, top, right, bottom), image_path
    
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

    def get_label_mappings(self):
        hierarchy = self.hierarchy_df

        mappings = {}

        for level in self.levels:
            labels = sorted(hierarchy[level].dropna().unique())

            level_mapping = {
                label: idx
                for idx, label in enumerate(labels)
            }
            
            level_mapping['<UNK>'] = len(labels)
            
            mappings[level] = level_mapping

        return mappings
    
    def get_class_counts(self):
        mappings = self.get_label_mappings()
        counts = {}

        for level in self.levels:
            counts[level] = len(mappings[level])
        
        return counts

    def __len__(self) -> int:
        """Returns the length of the dataset."""
        return len(self.df)
    
class BjergePreparationStrategy(PreparationStrategy):
    """
    Strategy for preparing crop and weed images.
    """
    def __init__(
        self,
        image_dir_path: str | Path | None,
        hierarchy_path: str,
        prepared_data_path: str | Path | None = PREPARED_DATA_NAME_BJERGE,
        imagenet_pretrained: bool = True,
        transform_strategy: str = "pad"
    ):
        self.df = pd.DataFrame(columns=["image_path", "species_name"])
        self.image_dir_path = (
            Path(image_dir_path) if image_dir_path is not None else None
        )
        self.hierarchy_path = hierarchy_path
        self.prepared_data_path = (
            Path(prepared_data_path)
            if prepared_data_path is not None
            else None
        )
        self.levels = ["order", "family", "genus", "species"]
        self.hierarchy_df = pd.read_csv(
                    self.hierarchy_path,
                    dtype={"scientific_label_id": int}
                ).set_index("scientific_label_id")
        self.use_imagenet_mean = imagenet_pretrained
        if transform_strategy not in {"pad", "resize_and_crop", "discard"}:
            raise ValueError(
                "transform_strategy must be 'pad', 'resize_and_crop', or 'discard'"
            )
        self.transform_strategy = transform_strategy
    
    def prepare(self, ext: str) -> None:
        if self.prepared_data_path is not None and self.prepared_data_path.is_file():
            self.df = pd.read_csv(self.prepared_data_path)
            required_columns = {"image_path", "species_name"}
            if not required_columns.issubset(self.df.columns):
                raise ValueError(
                    f"Prepared Bjerge data is missing columns: "
                    f"{sorted(required_columns - set(self.df.columns))}"
                )
            if not self.df.empty:
                self._discard_small_images()
                return

        if self.image_dir_path is None or not self.image_dir_path.is_dir():
            raise FileNotFoundError(
                "Bjerge prepared data is missing or empty, and a valid "
                "image_dir_path was not provided."
            )

        folder_list = [
            entry.name
            for entry in self.image_dir_path.iterdir()
            if entry.is_dir()
        ]

        rows = []
        for folder in folder_list:
            image_files = []
            with os.scandir(self.image_dir_path / folder) as entries:
                for entry in entries:
                    if entry.is_file() and entry.name.endswith('.jpg'):
                        image_files.append(entry.path)

            for image_path in image_files:
                rows.append({"image_path": image_path, "species_name": folder})

        self.df = pd.DataFrame(rows)
        if self.prepared_data_path is not None:
            self.prepared_data_path.parent.mkdir(parents=True, exist_ok=True)
            self.df.to_csv(self.prepared_data_path, index=False)
        self._discard_small_images()

    def _discard_small_images(self, target_size: int = 224) -> None:
        if self.transform_strategy != "discard" or self.df.empty:
            return

        keep_rows = []
        for row_index, image_path in self.df["image_path"].items():
            with Image.open(image_path) as image:
                if min(image.size) >= target_size:
                    keep_rows.append(row_index)

        discarded_count = len(self.df) - len(keep_rows)
        self.df = self.df.loc[keep_rows].reset_index(drop=True)
        print(
            f"Bjerge discard strategy: discarded {discarded_count} image(s) "
            f"smaller than {target_size}px on the short side; "
            f"kept {len(self.df)}.",
            flush=True,
        )

    # TODO: skal opdateres?
    def sample(self, idx: int) -> tuple[PILImage, Hierarchy, Bbox | None, str]:
        """Samples an image and its corresponding hierarchy and bounding box."""
        image_path = self.df["image_path"].iloc[idx]
        species_name = self.df["species_name"].iloc[idx]
        image = self._open_image_with_retry(image_path)
        padded_image = self.prepare_image(image)
        return padded_image, self.get_hierarchy(species_name), None, image_path

    # TODO: support for not full label
    def get_hierarchy(self, folder_name: str) -> Hierarchy:
        # read csv in hierarchy_path
        hierarchy_df = self.hierarchy_df

        parts = folder_name.split(" ")
        if len(parts) >= 4:
            # It's a species. Reconstruct the binomial name (Genus + Epithet)
            target_level = 'species'
            target_name = " ".join(parts[2:]) 
        elif len(parts) == 3:
            # It's a genus
            target_level = 'genus'
            target_name = parts[2]
        elif len(parts) == 2:
            target_level = 'family'
            target_name = parts[1]
        else:
            target_level = 'order'
            target_name = parts[0]

        # Search the appropriate column
        hierarchy_row = hierarchy_df[hierarchy_df[target_level] == target_name]

        if hierarchy_row.empty:
            raise ValueError(f"No hierarchy found for {target_level} '{target_name}' (from folder '{folder_name}')")

        row = hierarchy_row.iloc[0]

        # If the image is only identified to Genus, prevent it from inheriting a random Species from the CSV
        species_val = str(row["species"]) if target_level == 'species' else "nan"

        return Hierarchy(
            kingdom=str(row["kingdom"]).strip(),
            phylum=str(row["phylum"]).strip(),
            class_=str(row["class"]).strip(),
            order=str(row["order"]).strip(),
            family=str(row["family"]).strip(),
            genus=str(row["genus"]).strip(),
            species=species_val.strip()
        )

    def get_label_mappings(self):
        hierarchy = self.hierarchy_df

        mappings = {}

        for level in self.levels:
            labels = sorted(hierarchy[level].dropna().unique())

            level_mapping = {
                label: idx
                for idx, label in enumerate(labels)
            }
            
            level_mapping['<UNK>'] = len(labels)
            
            mappings[level] = level_mapping

        return mappings
    
    def get_class_counts(self):
        mappings = self.get_label_mappings()
        counts = {}

        for level in self.levels:
            counts[level] = len(mappings[level])
        
        return counts
    
    def prepare_image(self, image: PILImage) -> PILImage:
        if self.transform_strategy == "pad":
            return self._pad_image(
                image,
                None,
                target_size=224,
                use_imagenet_mean=self.use_imagenet_mean,
            )
        elif self.transform_strategy == "resize_and_crop":
            return self._resize_and_crop_image(image, target_size=224)
        elif self.transform_strategy == "discard":
            if min(image.size) < 224:
                raise ValueError(
                    "Discard strategy received an undersized image that should "
                    "have been filtered during prepare()."
                )
            return image
        else:
            raise ValueError(f"Unknown transform strategy: {self.transform_strategy}")

    @staticmethod
    def _pad_image(
        image: PILImage,
        bbox: Bbox | None = None,
        target_size: int = 224,
        use_imagenet_mean: bool = True,
    ) -> PILImage:
        width, height = image.size
        if min(width, height) >= target_size:
            return image

        delta_w = max(0, target_size - width)
        delta_h = max(0, target_size - height)
        padding = (
            delta_w // 2,
            delta_h // 2,
            delta_w - delta_w // 2,
            delta_h - delta_h // 2,
        )
        fill_color = (124, 116, 104) if use_imagenet_mean else (0, 0, 0)
        return ImageOps.expand(image, border=padding, fill=fill_color)

    @staticmethod
    def _resize_and_crop_image(image: PILImage, target_size: int = 224) -> PILImage:
        width, height = image.size
        if min(width, height) >= target_size:
            return image

        # Resize while maintaining aspect ratio
        if width < height:
            new_width = target_size
            new_height = int(target_size * height / width)
        else:
            new_height = target_size
            new_width = int(target_size * width / height)

        resized_image = image.resize(
            (new_width, new_height),
            Image.Resampling.LANCZOS,
        )

        # Center crop to target size
        left = (new_width - target_size) // 2
        top = (new_height - target_size) // 2
        right = left + target_size
        bottom = top + target_size

        return resized_image.crop((left, top, right, bottom))

    def __len__(self) -> int:
        """Returns the length of the dataset."""
        return len(self.df)
    
class IP102PreparationStrategy(PreparationStrategy):
    """
    Strategy for preparing IP102 dataset images.
    """
    def __init__(
        self,
        image_dir_path: str | Path | None,
        hierarchy_path: str,
        prepared_data_path: str | Path | None = PREPARED_DATA_NAME_IP102,
        imagenet_pretrained: bool = True,
        transform_strategy: str = "pad",
    ):
        self.df = pd.DataFrame(columns=["image_path", "label_id"])
        self.image_dir_path = (
            Path(image_dir_path) if image_dir_path is not None else None
        )
        self.hierarchy_path = hierarchy_path
        self.prepared_data_path = (
            Path(prepared_data_path)
            if prepared_data_path is not None
            else None
        )
        self.levels = ["order", "family", "genus", "species"]
        self.hierarchy_df = pd.read_csv(
                    self.hierarchy_path,
                    dtype={"label_id": int}
                ).set_index("label_id")
        self.use_imagenet_mean = imagenet_pretrained
        if transform_strategy not in {"pad", "resize_and_crop", "discard"}:
            raise ValueError(
                "transform_strategy must be 'pad', 'resize_and_crop', or 'discard'"
            )
        self.transform_strategy = transform_strategy
    
    def prepare(self, ext: str) -> None:
        if self.prepared_data_path is not None and self.prepared_data_path.is_file():
            self.df = pd.read_csv(self.prepared_data_path)
            required_columns = {"image_path", "label_id"}
            if not required_columns.issubset(self.df.columns):
                raise ValueError(
                    f"Prepared IP102 data is missing columns: "
                    f"{sorted(required_columns - set(self.df.columns))}"
                )
            if not self.df.empty:
                self._filter_undersized_images()
                return

        if self.image_dir_path is None or not self.image_dir_path.is_dir():
            raise FileNotFoundError(
                "IP102 prepared data is missing or empty, and a valid "
                "image_dir_path was not provided."
            )

        labels_to_disregard = ['14','19','40','48','54']
        folder_list = [
            entry.name for entry in self.image_dir_path.iterdir() if entry.is_dir()
        ]

        rows = []
        for folder in folder_list:
            if folder in labels_to_disregard:
                print(f"Disregarding label {folder}")
                continue
            label_id = folder 
            image_files = []
            with os.scandir(self.image_dir_path / folder) as entries:
                for entry in entries:
                    if entry.is_file() and entry.name.endswith('.jpg'):
                        image_files.append(entry.path)

            for image_path in image_files:
                rows.append({"image_path": image_path, "label_id": label_id})
        
        self.df = pd.DataFrame(rows)
        if self.prepared_data_path is not None:
            self.prepared_data_path.parent.mkdir(parents=True, exist_ok=True)
            self.df.to_csv(self.prepared_data_path, index=False)
        self._filter_undersized_images()

    def sample(self, idx: int) -> tuple[PILImage, Hierarchy, Bbox | None, str]:
        """Samples an image and its corresponding hierarchy and bounding box."""
        image_path = self.df["image_path"].iloc[idx]
        label_id = self.df["label_id"].iloc[idx]
        image = self._open_image_with_retry(image_path)
        prepared_image = self.prepare_image(image)
        return prepared_image, self.get_hierarchy(label_id), None, image_path

    def get_hierarchy(self, label_id) -> Hierarchy:
        hierarchy_df = self.hierarchy_df
        search_id = int(label_id)

        try:
            # Since label_id is the index, use .loc directly
            row = hierarchy_df.loc[search_id]
        except KeyError:
            raise ValueError(f"No hierarchy found for label_id {search_id}")

        # If there are duplicate index entries, take the first one
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]

        return Hierarchy(
            kingdom=str(row["kingdom"]).strip(),
            phylum=str(row["phylum"]).strip(),
            class_=str(row["class"]).strip(),
            order=str(row["order"]).strip(),
            family=str(row["family"]).strip(),
            genus=str(row["genus"]).strip(),
            species=str(row["species"]).strip()
        )

    def get_label_mappings(self):
        hierarchy = self.hierarchy_df

        mappings = {}

        for level in self.levels:
            labels = sorted(hierarchy[level].dropna().unique())

            level_mapping = {
                label: idx
                for idx, label in enumerate(labels)
            }

            level_mapping['<UNK>'] = len(labels)
            
            mappings[level] = level_mapping

        return mappings
    
    def get_class_counts(self):
        mappings = self.get_label_mappings()
        counts = {}

        for level in self.levels:
            counts[level] = len(mappings[level])
        
        return counts

    @staticmethod
    def _pad_image(image: PILImage, bbox: Bbox | None = None, target_size: int = 224, use_imagenet_mean = True) -> PILImage:
            width, height = image.size
            smallest_side = min(width, height)
            if smallest_side >= target_size:
                return image  # No padding needed
            else:
                # Calculate padding
                delta_w = target_size - width if width < target_size else 0
                delta_h = target_size - height if height < target_size else 0
                padding = (delta_w // 2, delta_h // 2, delta_w - (delta_w // 2), delta_h - (delta_h // 2))
                fill_color = (124, 116, 104) if use_imagenet_mean else (0, 0, 0)
                return ImageOps.expand(image, padding, fill=fill_color)  # Pad with black or imagenet mean to get black after normalization

    def prepare_image(self, image: PILImage) -> PILImage:
        if self.transform_strategy == "pad":
            return self._pad_image(
                image,
                None,
                target_size=224,
                use_imagenet_mean=self.use_imagenet_mean,
            )
        if self.transform_strategy == "resize_and_crop":
            return self._resize_and_crop_image(image, target_size=224)
        if self.transform_strategy == "discard":
            if min(image.size) < 224:
                raise ValueError(
                    "Discard strategy received an undersized image that should "
                    "have been filtered during prepare()."
                )
            return image
        raise ValueError(f"Unknown transform strategy: {self.transform_strategy}")
        
    def __len__(self) -> int:
        """Returns the length of the dataset."""
        return len(self.df)


class GBIFPreparationStrategy(PreparationStrategy):
    """
    Strategy for preparing GBIF dataset images.
    """
    def __init__(self, image_dir_path: str, hierarchy_path: str, prepared_data_path: str):
        self.df = pd.DataFrame(columns=["image_path", "gbifID"])
        self.image_dir_path = image_dir_path
        self.hierarchy_path = hierarchy_path
        self.hierarchy_df = pd.read_csv(
            self.hierarchy_path,
            dtype={"gbifID": int}
        ).set_index("gbifID")
        self.prepared_data_path = prepared_data_path
        self.levels = ["order", "family", "genus", "species"]
        
    def prepare(self, ext: str) -> None:
        if Path(self.prepared_data_path).exists():
            self.df = pd.read_csv(self.prepared_data_path)
        if self.df.empty:
            image_root = Path(self.image_dir_path)
            output_path = Path(self.prepared_data_path)
            batch_dir = output_path.parent / "prepared_data_batches"
            batch_dir.mkdir(parents=True, exist_ok=True)
            batch_prefix = output_path.stem

            extension = ext.replace("*", "").lower()

            folders = sorted(
                entry
                for entry in image_root.iterdir()
                if entry.is_dir()
            )

            total_folders = len(folders)
            total_images = 0
            start_time = time.time()

            print(
                f"Found {total_folders} image folders",
                flush=True,
            )

            # --------------------------------------------------------
            # Process folders individually
            # --------------------------------------------------------

            for folder_number, folder in enumerate(folders, start=1):

                # Hash avoids collisions between similarly named folders.
                folder_hash = hashlib.sha256(
                    str(image_root.resolve() / folder.name).encode("utf-8")
                ).hexdigest()[:16]

                batch_path = batch_dir / f"{batch_prefix}_{folder_hash}.csv"

                if batch_path.exists():
                    print(
                        f"[{folder_number}/{total_folders}] "
                        f"Skipping completed folder: {folder.name}",
                        flush=True,
                    )
                    continue

                rows = []

                with os.scandir(folder) as entries:
                    for entry in entries:
                        if not entry.is_file():
                            continue

                        if not entry.name.lower().endswith(extension):
                            continue

                        gbif_id = entry.name.split("_")[0]

                        rows.append((entry.path, gbif_id))

                # Write to temporary file first.
                temp_path = batch_path.with_suffix(".csv.tmp")

                with open(temp_path, "w", newline="") as file:
                    writer = csv.writer(file)
                    writer.writerow(["image_path", "gbifID"])
                    writer.writerows(rows)

                # Atomic rename on the same filesystem.
                os.replace(temp_path, batch_path)

                total_images += len(rows)

                elapsed = time.time() - start_time

                print(
                    f"[{folder_number}/{total_folders}] "
                    f"Completed {folder.name}: "
                    f"{len(rows):,} images | "
                    f"New images this run: {total_images:,} | "
                    f"Elapsed: {elapsed:.1f}s",
                    flush=True,
                )

            # --------------------------------------------------------
            # Combine completed batches
            # --------------------------------------------------------

            print("Combining batches...", flush=True)

            temp_output = output_path.with_suffix(".csv.tmp")

            with open(temp_output, "w", newline="") as destination:
                writer = csv.writer(destination)
                writer.writerow(["image_path", "gbifID"])

                for folder in folders:
                    folder_hash = hashlib.sha256(
                        str(image_root.resolve() / folder.name).encode("utf-8")
                    ).hexdigest()[:16]

                    batch_path = batch_dir / f"{batch_prefix}_{folder_hash}.csv"

                    if not batch_path.is_file():
                        raise RuntimeError(
                            f"Missing batch for folder: {folder.name}"
                        )

                    with open(batch_path, "r", newline="") as source:
                        reader = csv.reader(source)
                        next(reader)

                        for row in reader:
                            writer.writerow(row)

            os.replace(temp_output, output_path)

            print(
                f"Preparation completed: {output_path}",
                flush=True,
            )

            print("reading into df")
            self.df = pd.read_csv(self.prepared_data_path)

        
    def sample(self, idx: int) -> tuple[PILImage, Hierarchy, Bbox | None, str]:
        """Samples an image and its corresponding hierarchy and bounding box."""
        image_path = self.df["image_path"].iloc[idx]
        gbif_id = int(self.df["gbifID"].iloc[idx])
        image = self._open_image_with_retry(image_path)
        #tensor = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255.0
        return image, self.get_hierarchy(gbif_id), None, image_path


    def get_hierarchy(self, gbif_id: int) -> Hierarchy:
        # read csv in hierarchy_path
        try:
            row = self.hierarchy_df.loc[gbif_id]
        except KeyError:
            raise ValueError(
                f"No hierarchy found for gbifID {gbif_id}"
            )

        return Hierarchy(
            kingdom=str(row["kingdom"]),
            phylum=str(row["phylum"]),
            class_=str(row["class"]),
            order=str(row["order"]),
            family=str(row["family"]),
            genus=str(row["genus"]),
            species=str(row["species"]),
        )

    # hierarchies contained in the specific dataset 
    def get_filtered_hierarchies(self):
        hierarchy = self.hierarchy_df.loc[
            self.df["gbifID"].astype(int)
        ]

        return hierarchy

    def get_label_mappings(self):
        hierarchy = self.hierarchy_df

        mappings = {}

        for level in self.levels:
            labels = sorted(hierarchy[level].dropna().unique())

            level_mapping = {
                label: idx
                for idx, label in enumerate(labels)
            }
            
            level_mapping['<UNK>'] = len(labels)
            
            mappings[level] = level_mapping

        return mappings

    def get_class_counts(self):
        mappings = self.get_label_mappings()
        counts = {}

        for level in self.levels:
            counts[level] = len(mappings[level])
        
        return counts

    def get_prediction_tree(self, tree_file_path):
        if tree_file_path.exists():
            with open(tree_file_path, 'r') as f:
                return json.load(f)
        else:
            # we need to generate the tree first
            hierarchies = self.hierarchy_df
            mappings = self.get_label_mappings()
            unique_paths = hierarchies[self.levels].drop_duplicates().dropna()

            for level in self.levels:
                unique_paths[level] = unique_paths[level].map(mappings[level])

            valid_paths = unique_paths.astype(int).values.tolist()

            with open(tree_file_path, 'w') as f:
                json.dump(valid_paths, f)

            return valid_paths
    
    def get_parent_child_matrices(self, tree_file_path):
        paths = self.get_prediction_tree(tree_file_path)

        mappings = self.get_label_mappings()

        matrices = []

        for i in range(len(self.levels) - 1):
            parent_level = self.levels[i]
            child_level = self.levels[i + 1]

            n_parents = len(mappings[parent_level])
            n_children = len(mappings[child_level])

            matrix = torch.zeros(
                (n_parents, n_children),
                dtype=torch.float32
            )

            for path in paths:
                parent_idx = path[i]
                child_idx = path[i + 1]

                matrix[parent_idx, child_idx] = 1.0

            matrices.append(matrix)

        return tuple(matrices)

    def get_sample_counts(self):
        """
        Calculates the number of samples per class for each hierarchical level
        based strictly on the images present in the current dataframe (self.df).
        """
        mappings = self.get_label_mappings()
        gbif_ids = self.df["gbifID"].astype(int)
        # .loc will return a dataframe with one row per image, preserving the counts.
        split_hierarchies = self.hierarchy_df.loc[gbif_ids]
        
        sample_counts = []
        
        for level in self.levels:
            num_classes = len(mappings[level])
            
            # initialize counts with 1 (instead of 0) to avoid division by zero in loss calculations
            counts = np.ones(num_classes, dtype=np.float32)
            
            # 3. Map the string labels to integer IDs for this level
            level_labels = split_hierarchies[level]
            mapped_ids = level_labels.map(mappings[level])
            
            # count occurrences
            # Drop any unmapped/NaN values before counting
            mapped_ids = mapped_ids.dropna().astype(int)
            value_counts = mapped_ids.value_counts()
            
            # populate the array with actual counts
            for class_idx, count in value_counts.items():
                counts[class_idx] = count
                
            sample_counts.append(counts.tolist())
            
        return sample_counts    



    def __len__(self) -> int:
        """Returns the length of the dataset."""
        return len(self.df)



