from pathlib import Path
import sys
sys.path.append(
    str(Path(__file__).resolve().parents[3])
)
from config import EXTERNAL_GBIF, COLOR_PALETTE
import pandas as pd 
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import Subset, DataLoader
import matplotlib.pyplot as plt
import shutil

DOMAIN = "insects"
image_dir_path = Path(EXTERNAL_GBIF) / DOMAIN / "images"
hierarchy_path = Path(EXTERNAL_GBIF) / DOMAIN / "occurrences/second_filtering/occurrences_filtered_EUROPE_crop_list_fao_short.csv"
prepared_data_path = Path(EXTERNAL_GBIF) / DOMAIN / "prepared_data.csv"

# stratified split
# prepared data har image_path og gbifID 
# sampling so we have only one image per occcurrence


prepared_data_df = pd.read_csv(prepared_data_path)

# Make sure gbifID has the same type in both dataframes
prepared_data_df["gbifID"] = prepared_data_df["gbifID"].astype(int)

# Prepared data can contain multiple images for one occurrence. Choose one
# reproducibly so each occurrence contributes exactly once to the split.
prepared_data_df = (
    prepared_data_df
    .groupby("gbifID", group_keys=False)
    .sample(n=1, random_state=42)
    .reset_index(drop=True)
)

hierarchy_df = pd.read_csv(
    hierarchy_path,
    usecols=["gbifID", "species"]
)

hierarchy_df["gbifID"] = hierarchy_df["gbifID"].astype(int)

prepared_data_df = prepared_data_df.merge(
    hierarchy_df,
    on="gbifID",
    how="inner"
)

# NOTE: nice to have when tesning small datasets 
species_counts = prepared_data_df["species"].value_counts()
prepared_data_df = prepared_data_df[
    prepared_data_df["species"].isin(
        species_counts[species_counts >= 10].index
    )
]


# --------------------------------------------------
# Stratified train/test split based on species
# --------------------------------------------------

splitter_train_test = StratifiedShuffleSplit(
    n_splits=1,
    test_size=0.3,
    random_state=42
)

train_idx, test_val_idx = next(
    splitter_train_test.split(prepared_data_df, prepared_data_df["species"])
)

train_df = prepared_data_df.iloc[train_idx].reset_index(drop=True)
test_val_df = prepared_data_df.iloc[test_val_idx].reset_index(drop=True)

splitter_val_test  = StratifiedShuffleSplit(
    n_splits=1,
    test_size=0.5,
    random_state=42
)

val_idx, test_idx = next(
    splitter_val_test.split(test_val_df, test_val_df["species"])
)

val_df = test_val_df.iloc[val_idx].reset_index(drop=True)
test_df = test_val_df.iloc[test_idx].reset_index(drop=True)

# --------------------------------------------------
# Save split
# --------------------------------------------------

train_path = Path(EXTERNAL_GBIF) / DOMAIN / "train.csv"
val_path = Path(EXTERNAL_GBIF) / DOMAIN / "val.csv"
test_path = Path(EXTERNAL_GBIF) / DOMAIN / "test.csv"

print(f"Total samples: {len(prepared_data_df)}")
print(f"Train: {len(train_df)}")
print(f"Val:   {len(val_df)}")
print(f"Test:  {len(test_df)}")
print(f"Species: {prepared_data_df['species'].nunique()}")



train_images_paths = train_df["image_path"].tolist()
val_images_paths = val_df["image_path"].tolist()
test_images_paths = test_df["image_path"].tolist() 

# Move train images
counter = 0
for image_path in train_images_paths:
    if Path(image_path).exists():
        image_dir = Path(image_path).parent.parent
        species = Path(image_path).parent.name
        file_name = Path(image_path).name
        new_path = image_dir / "train" / species / file_name
        new_path.parent.mkdir(parents=True, exist_ok=True)
        # update path in csv
        prepared_data_df.loc[prepared_data_df["image_path"] == image_path, "image_path"] = str(new_path)
        train_df.loc[train_df["image_path"] == image_path, "image_path"] = str(new_path)
        shutil.move(image_path, str(new_path))
    else:
        counter +=1

print(f"Missing {counter} images")

# Move validation images
for image_path in val_images_paths:
    if Path(image_path).exists():
        image_dir = Path(image_path).parent.parent
        species = Path(image_path).parent.name
        file_name = Path(image_path).name
        new_path = image_dir / "val" / species / file_name
        new_path.parent.mkdir(parents=True, exist_ok=True)
        prepared_data_df.loc[prepared_data_df["image_path"] == image_path, "image_path"] = str(new_path)
        val_df.loc[val_df["image_path"] == image_path, "image_path"] = str(new_path)
        shutil.move(image_path, str(new_path))
    else:
        print("VAL - Missing ", image_path)

# Move test images
for image_path in test_images_paths:
    if Path(image_path).exists():
        image_dir = Path(image_path).parent.parent
        species = Path(image_path).parent.name
        file_name = Path(image_path).name
        new_path = image_dir / "test" / species / file_name
        new_path.parent.mkdir(parents=True, exist_ok=True)
        prepared_data_df.loc[prepared_data_df["image_path"] == image_path, "image_path"] = str(new_path)
        test_df.loc[test_df["image_path"] == image_path, "image_path"] = str(new_path)
        shutil.move(image_path, str(new_path))
    else:
        print("TEST - Missing ", image_path)

train_df.to_csv(train_path, index=False)
val_df.to_csv(val_path, index=False)
test_df.to_csv(test_path, index=False)
prepared_data_df.to_csv(prepared_data_path.parent / "prepared_data_single.csv", index=False)

#/Volumes/Ekstern/Speciale/data/gbif/plants/images/train/5893704534_1.jpg
## sanity check 
train_paths = set(train_df["image_path"].tolist())
val_paths = set(val_df["image_path"].tolist())
test_paths = set(test_df["image_path"].tolist())
assert train_paths.isdisjoint(val_paths), "Images shared between train and val!"
assert train_paths.isdisjoint(test_paths), "Images shared between train and test!"
assert val_paths.isdisjoint(test_paths), "Images shared between val and test!"

## plot distribution of species in train, val and test sets
def plot_distribution():
    train_counts = train_df["species"].value_counts().sort_index()
    val_counts = val_df["species"].value_counts().sort_index()
    test_counts = test_df["species"].value_counts().sort_index()

    species = sorted(
        set(train_counts.index) | set(val_counts.index) | set(test_counts.index)
    )

    train_counts = train_counts.reindex(species, fill_value=0)
    val_counts = val_counts.reindex(species, fill_value=0)
    test_counts = test_counts.reindex(species, fill_value=0)

    x = range(len(species))

    plt.figure(figsize=(14, 6))

    plt.bar(x, train_counts, label="Train", color=COLOR_PALETTE[DOMAIN]["dark"], edgecolor="white", linewidth=1)
    plt.bar(x, val_counts, bottom=train_counts, label="Val", color=COLOR_PALETTE[DOMAIN]["mid"], edgecolor="white", linewidth=1)
    plt.bar(x, test_counts, bottom=train_counts + val_counts, label="Test", color=COLOR_PALETTE[DOMAIN]["light"], edgecolor="white", linewidth=1)

    plt.xticks(x, species, rotation=90)
    plt.xlabel("Species")
    plt.ylabel("Number of occurrences")
    plt.title("Species distribution in train, val and test sets")
    plt.legend()

    plt.tight_layout()

    figure_path = Path(EXTERNAL_GBIF) / DOMAIN / "species_distribution.png"
    plt.savefig(figure_path, dpi=300)
    plt.close()

    print(f"Saved distribution figure to: {figure_path}")

plot_distribution()