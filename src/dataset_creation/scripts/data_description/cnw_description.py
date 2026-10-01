import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.modeling.data_processing.datasets import CropAndWeed
from src.modeling.data_processing.preparation import CropAndWeedPreparationStrategy
from torch.utils.data import DataLoader
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.container import BarContainer
import pandas as pd
from typing import cast
from src.dataset_creation.config import HIERARCHY_PATH_CNW, PREPARED_DATA_NAME_CNW , IMAGE_DIR_PATH_CNW, BBOX_DIR_PATH_CNW

# Create CropAndWeed dataset
strategy = CropAndWeedPreparationStrategy(image_dir_path=IMAGE_DIR_PATH_CNW, hierarchy_path=str(HIERARCHY_PATH_CNW), bbox_dir_path=BBOX_DIR_PATH_CNW)
dataset = CropAndWeed(strategy=strategy)

df = pd.read_csv(PREPARED_DATA_NAME_CNW)
hierarchy_df = pd.read_csv(HIERARCHY_PATH_CNW)
print(PREPARED_DATA_NAME_CNW)
print(df.head())

df_joined = df.join(hierarchy_df.set_index("scientific_label_id"), on="hierarchy_id", how="left") 
print(df_joined.head())
#print(hierarchy_df.head())

df["hierarchy_id"].value_counts()

counts = df["hierarchy_id"].value_counts()

label_counts = (
    df_joined.groupby(["hierarchy_id", "species"], dropna=False)
    .size()
    .reset_index(name="count")
    .sort_values("count", ascending=False)
)

print(label_counts)

# for row in label_counts.itertuples(index=False):
#     print(row.hierarchy_id, row.species, row.count)

#### Print class distribution statistics
print(counts)
print()
print("Number of species:", df["hierarchy_id"].nunique())
print("Total samples:", len(df))
print("Smallest class:", counts.idxmin(), counts.min())
print("Largest class:", counts.idxmax(), counts.max())
print("Mean samples per species:", counts.mean())
print("Std dev samples per species:", counts.std())
print("Median samples per species:", counts.median())

#### print number of missing values in each column
print("not a number hierarchy id ", df["hierarchy_id"].isna().sum())
print("not a number left ", df["left"].isna().sum())
print("not a number top ", df["top"].isna().sum())
print("not a number right ", df["right"].isna().sum())
print("not a number bottom ", df["bottom"].isna().sum())
print("not a number bbox number ", df["bbox_number"].isna().sum())
print("not a number image_path ", df["image_path"].isna().sum())

# plot hierarchy id value counts
axes = df_joined["species"].value_counts().plot(kind='bar', figsize=(16, 6), title='Label distribution')

axes.set_ylabel("Number of samples")
axes.set_xlabel("Label")

#plt.show()
plt.savefig("label_distribution.png", dpi=300, bbox_inches='tight')