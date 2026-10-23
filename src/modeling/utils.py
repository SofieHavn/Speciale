import pandas as pd
from torch.utils.data import Subset
from tqdm import tqdm

# filter ood and not fully labelled
def filter_ood_samples(base_dataset, mappings, dataset_name="Dataset"):
    levels = ("order", "family", "genus", "species")

    if isinstance(base_dataset, pd.DataFrame):
        missing = set(levels) - set(base_dataset.columns)
        if missing:
            raise ValueError(
                "Manifest must be enriched with taxonomy before OOD filtering; "
                f"missing columns: {sorted(missing)}"
            )

        valid = pd.Series(True, index=base_dataset.index)
        for level in levels:
            valid &= base_dataset[level].isin(mappings[level])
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
            getattr(hierarchy, level) not in mappings[level]
            for level in levels
        ):
            continue
            
        valid_indices.append(i)
        
    print(f"{dataset_name}: Kept {len(valid_indices)} / {len(base_dataset)} samples.")
    return valid_indices