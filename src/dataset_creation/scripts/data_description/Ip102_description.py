import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from data_processing.datasets import IP102
from data_processing.preparation import IP102PreparationStrategy
from torch.utils.data import DataLoader
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.container import BarContainer
import pandas as pd
from typing import cast
from src.dataset_creation.config import IMAGE_DIR_PATH_IP102, HIERARCHY_PATH_IP102, PREPARED_DATA_NAME_IP102

##labels that are on genus level 
genus_level_labels = [65, 66, 68, 93]
family_level_labels = [24, 37, 101, 15, 58, 50, 51,70,32]


# # Create IP102 dataset
strategy = IP102PreparationStrategy(image_dir_path=IMAGE_DIR_PATH_IP102, 
                                       hierarchy_path=str(HIERARCHY_PATH_IP102))

dataset = IP102(strategy=strategy)

df = pd.read_csv(PREPARED_DATA_NAME_IP102)
hierarchy_df = pd.read_csv(HIERARCHY_PATH_IP102)
#print(PREPARED_DATA_NAME_CNW)
print(df.head())

df_joined = df.join(hierarchy_df.set_index("label_id"), on="label_id", how="left") 
print(df_joined.head())
#print(hierarchy_df.head())

df["label_id"].value_counts()

counts = df["label_id"].value_counts()

label_counts = (
    df_joined.groupby(["label_id", "species"], dropna=False)
    .size()
    .reset_index(name="count")
    .sort_values("count", ascending=False)
)

df_genus = df_joined[df_joined["label_id"].isin(genus_level_labels)]
df_family = df_joined[df_joined["label_id"].isin(family_level_labels)]
df_species = df_joined[~df_joined["label_id"].isin(genus_level_labels + family_level_labels)]

# print(label_counts)

# # for row in label_counts.itertuples(index=False):
# #     print(row.hierarchy_id, row.species, row.count)

# #### Print class distribution statistics
print(counts)
print("Number of labels:", df["label_id"].nunique())
print("Total samples:", len(df))
print("Total genus samples:", len(df_genus))
print("Total family samples:", len(df_family))
print("Total species samples:", len(df_species))
print("Smallest class:", counts.idxmin(), counts.min())
print("Largest class:", counts.idxmax(), counts.max())
print("Mean samples per species:", counts.mean())
print("Std dev samples per species:", counts.std())
print("Median samples per species:", counts.median())

#### print number of missing values in each column
print("not a number label id ", df["label_id"].isna().sum())
print("not a number image_path ", df["image_path"].isna().sum())
print("How many samples  can not be interpretet to species level", df_joined["species"].isna().sum())

### Print number of samples that can not be interpreted to genus level

# plot hierarchy id value counts
axes = df_joined["species"].value_counts().plot(kind='bar', figsize=(16, 6), title='Label distribution')

axes.set_ylabel("Number of samples")
axes.set_xlabel("Label")

#plt.show()
plt.savefig("label_distribution.png", dpi=300, bbox_inches='tight')


