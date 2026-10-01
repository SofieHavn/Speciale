import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))
from data_processing.datasets import CropAndWeed, Bjerge
from data_processing.preparation import CropAndWeedPreparationStrategy, BjergePreparationStrategy
from torch.utils.data import DataLoader
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.container import BarContainer
import pandas as pd
from typing import cast
from src.dataset_creation.config import HIERARCHY_PATH_BJERGE, PREPARED_DATA_NAME_BJERGE, IMAGE_DIR_PATH_BJERGE

#Create Bjerge dataset
strategy = BjergePreparationStrategy(image_dir_path=IMAGE_DIR_PATH_BJERGE, 
                                          hierarchy_path=str(HIERARCHY_PATH_BJERGE))
dataset = Bjerge(strategy=strategy)


# Describe
df = pd.read_csv(PREPARED_DATA_NAME_BJERGE)
hierarchy_df = pd.read_csv(HIERARCHY_PATH_BJERGE)
print(PREPARED_DATA_NAME_BJERGE)
print(df.head())



df_joined = df.join(hierarchy_df.set_index("species"), on="species_name", how="left") 
print(df_joined.head())
#print(hierarchy_df.head())

df["species_name"].value_counts()

counts = df["species_name"].value_counts()

#### Print class distribution statistics
print(counts)
print()
print("Number of species:", df["species_name"].nunique())
print("Total samples:", len(df))
print("Smallest class:", counts.idxmin(), counts.min())
print("Largest class:", counts.idxmax(), counts.max())
print("Mean samples per species:", counts.mean())
print("Std dev samples per species:", counts.std())
print("Median samples per species:", counts.median())

#### print number of missing values in each column
print("not a number species_name ", df["species_name"].isna().sum())
print("not a number image_path ", df["image_path"].isna().sum())

# plot hierarchy id value counts
axes = df_joined["species_name"].value_counts().plot(kind='bar', figsize=(16, 6), title='Label distribution')

axes.set_ylabel("Number of samples")
axes.set_xlabel("Label")

#plt.show()
plt.savefig("label_distribution_bjerge.png", dpi=300, bbox_inches='tight')