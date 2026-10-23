from torch.utils.data import Subset
from tqdm import tqdm

# filter ood and not fully labelled
def filter_ood_samples(base_dataset, mappings, dataset_name="Dataset"):
    valid_indices = []
    
    print(f"Filtering {dataset_name} for in-distribution classes...")
    for i in tqdm(range(len(base_dataset)), desc=f"Filtering {dataset_name}"):
        # base_dataset[i] returns (image, hierarchy, bbox, image_path)
        _, hierarchy, _, _ = base_dataset[i]
        
        if any(
            getattr(hierarchy, level) not in mappings[level]
            for level in ("order", "family", "genus", "species")
        ):
            continue
            
        valid_indices.append(i)
        
    print(f"{dataset_name}: Kept {len(valid_indices)} / {len(base_dataset)} samples.")
    return valid_indices