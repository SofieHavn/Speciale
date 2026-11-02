from pathlib import Path
import pandas as pd
from torch.utils.data import Subset
from tqdm import tqdm
from PIL import Image



def validate_train_val_data(
    hierarchy_path,
    train_data_path,
    val_data_path,
    train_image_dir_path,
    val_image_dir_path,
    test_datasets=None,
):
    paths = {
        "Hierarchy CSV": hierarchy_path,
        "Train CSV": train_data_path,
        "Val CSV": val_data_path,
        "Train image directory": train_image_dir_path,
        "Val image directory": val_image_dir_path,
    }

    print("\n=== DATA PATH CHECK ===", flush=True)
    for name, path in paths.items():
        print(f"{name}: {path}", flush=True)
        if not path.exists():
            raise FileNotFoundError(f"{name} does not exist: {path}")
    print("All paths exist!", flush=True)

    print("\n=== TRAIN / VAL CSV CHECK ===", flush=True)
    train_df = pd.read_csv(train_data_path)
    val_df = pd.read_csv(val_data_path)

    for name, dataframe in (("TRAIN", train_df), ("VAL", val_df)):
        print(f"\n{name}:", flush=True)
        print(f"Rows: {len(dataframe)}", flush=True)
        print(f"Columns: {dataframe.columns.tolist()}", flush=True)
        print(
            dataframe[["gbifID", "image_path"]]
            .head(3)
            .to_string(index=False),
            flush=True,
        )

        required_columns = {"gbifID", "image_path"}
        if not required_columns.issubset(dataframe.columns):
            raise ValueError(f"{name} is missing required columns")
        if dataframe.empty:
            raise ValueError(f"{name} CSV is empty")

    overlap = set(train_df["gbifID"]) & set(val_df["gbifID"])
    print(f"\nOverlapping gbifIDs: {len(overlap)}", flush=True)
    if overlap:
        raise ValueError(f"Train and val overlap on {len(overlap)} gbifIDs")
    print("Train/val CSV checks passed!", flush=True)

    for dataset_name, dataset_paths in (test_datasets or {}).items():
        image_dir_path = Path(dataset_paths["image_dir"])
        test_hierarchy_path = Path(dataset_paths["hierarchy_path"])
        id_column = dataset_paths["id_column"]

        print(f"\n=== {dataset_name.upper()} TEST DATA CHECK ===", flush=True)
        for label, path in (
            ("Image directory", image_dir_path),
            ("Hierarchy CSV", test_hierarchy_path),
        ):
            print(f"{dataset_name} {label}: {path}", flush=True)
            if not path.exists():
                raise FileNotFoundError(
                    f"{dataset_name} {label} does not exist: {path}"
                )

        if not image_dir_path.is_dir():
            raise NotADirectoryError(
                f"{dataset_name} image path is not a directory: {image_dir_path}"
            )

        
        if not any(image_dir_path.glob("*/*.jpg")) and not any(image_dir_path.glob("*.jpg")) :
            raise ValueError(
                f"{dataset_name} image directory contains no class/*.jpg images: "
                f"{image_dir_path}"
            )

        hierarchy_df = pd.read_csv(test_hierarchy_path)
        required_columns = {
            id_column,
            "kingdom",
            "phylum",
            "class",
            "order",
            "family",
            "genus",
            "species",
        }
        missing_columns = required_columns - set(hierarchy_df.columns)
        if missing_columns:
            raise ValueError(
                f"{dataset_name} hierarchy CSV is missing required columns: "
                f"{sorted(missing_columns)}"
            )
        if hierarchy_df.empty:
            raise ValueError(f"{dataset_name} hierarchy CSV is empty")

        print(
            f"{dataset_name}: {len(hierarchy_df)} hierarchy rows and test images found.",
            flush=True,
        )


# filter ood and not fully labelled
# filter species that the model has not seen 
def filter_ood_samples(base_dataset, mappings, dataset_name="Dataset"):
    levels = ("order", "family", "genus", "species")
    normalized_mappings = {
        level: {
            label.strip() if isinstance(label, str) else label
            for label in mappings[level]
        }
        for level in levels
    }

    if isinstance(base_dataset, pd.DataFrame):
        missing = set(levels) - set(base_dataset.columns)
        if missing:
            raise ValueError(
                "Manifest must be enriched with taxonomy before OOD filtering; "
                f"missing columns: {sorted(missing)}"
            )

        valid = pd.Series(True, index=base_dataset.index)
        for level in levels:
            labels = base_dataset[level].astype("string").str.strip()
            valid &= labels.isin(normalized_mappings[level])
        valid_indices = [
            index for index, is_valid in enumerate(valid.to_numpy()) if is_valid
        ]
        print(
            f"{dataset_name}: Kept {len(valid_indices)} / "
            f"{len(base_dataset)} samples."
        )
        return valid_indices

    valid_indices = []
    
    print(f"Filtering {dataset_name} for in-distribution classes...")
    for i in tqdm(range(len(base_dataset)), desc=f"Filtering {dataset_name}"):
        # base_dataset[i] returns (image, hierarchy, bbox, image_path)
        _, hierarchy, _, _ = base_dataset[i]
        
        if any(
            getattr(hierarchy, level).strip()
            not in normalized_mappings[level]
            for level in levels
        ):
            continue
            
        valid_indices.append(i)
        
    print(f"{dataset_name}: Kept {len(valid_indices)} / {len(base_dataset)} samples.")
    return valid_indices

def filter_unseen_species(
    base_dataset,
    mappings,
    dataset_name="Dataset",
):
    # Require known labels only at these levels.
    # Species are deliberately allowed to be unseen.
    required_levels = ("order", "family", "genus")

    normalized_mappings = {
        level: {
            label.strip() if isinstance(label, str) else label
            for label in mappings[level]
        }
        for level in required_levels
    }

    valid_indices = []

    print(f"Filtering {dataset_name} for known higher-level taxonomy...")

    for i in tqdm(range(len(base_dataset)), desc=f"Filtering {dataset_name}"):
        _, hierarchy, _, _ = base_dataset[i]

        if all(
            (
                getattr(hierarchy, level).strip()
                if isinstance(getattr(hierarchy, level), str)
                else getattr(hierarchy, level)
            ) in normalized_mappings[level]
            for level in required_levels
        ):
            valid_indices.append(i)

    print(
        f"{dataset_name}: Kept {len(valid_indices)} / "
        f"{len(base_dataset)} samples."
    )

    return valid_indices

def filter_to_shared_classes(
    base_dataset,
    reference_dataset,
    mappings,
    level="species",
    dataset_name="Dataset",
):
    def dataset_labels(dataset):
        strategy = dataset.strategy
        if hasattr(strategy, "get_filtered_hierarchies"):
            hierarchy = strategy.get_filtered_hierarchies()
            return hierarchy[level].reset_index(drop=True)

        dataframe = strategy.df
        if level == "species" and "species_name" in dataframe.columns:
            folder_labels = {
                folder_name: getattr(strategy.get_hierarchy(folder_name), level)
                for folder_name in dataframe["species_name"].dropna().unique()
            }
            return dataframe["species_name"].map(folder_labels).reset_index(drop=True)

        if "label_id" in dataframe.columns:
            label_labels = {
                label_id: getattr(strategy.get_hierarchy(label_id), level)
                for label_id in dataframe["label_id"].dropna().unique()
            }
            return dataframe["label_id"].map(label_labels).reset_index(drop=True)

        if "hierarchy_id" in dataframe.columns:
            label_labels = {
                label_id: getattr(strategy.get_hierarchy(label_id), level)
                for label_id in dataframe["hierarchy_id"].dropna().unique()
            }
            return dataframe["hierarchy_id"].map(label_labels).reset_index(drop=True)
        
    
        raise ValueError(
            f"Cannot read {level} labels from {type(strategy).__name__} metadata"
        )

    label_to_id = {
        str(label).strip(): class_id
        for label, class_id in mappings[level].items()
    }
    reference_labels = dataset_labels(reference_dataset)
    reference_species = {
        str(label).strip()
        for label in reference_labels.dropna().unique()
        if str(label).strip() in label_to_id
    }
    base_labels = dataset_labels(base_dataset).map(
        lambda label: str(label).strip() if pd.notna(label) else None
    )
    base_species = {
        label for label in base_labels.dropna().unique() if label in label_to_id
    }
    shared_species = base_species & reference_species
    indices = [
        index for index, label in enumerate(base_labels)
        if label in shared_species
    ]
    subset_species = set(base_labels.iloc[indices].dropna().unique())
    reference_only_species = reference_species - subset_species

    print(
        f"{dataset_name}: Kept {len(indices)} / {len(base_labels)} samples "
        f"across {len(subset_species)} shared {level} classes."
    )
    print(f"Shared {level} labels: {sorted(subset_species)}")
    print(
        f"Reference {level} labels absent from the subset "
        f"({len(reference_only_species)}): {sorted(reference_only_species)}"
    )
    print(
        f"Subset equals the mapped species intersection: "
        f"{subset_species == shared_species}"
    )
    return indices


