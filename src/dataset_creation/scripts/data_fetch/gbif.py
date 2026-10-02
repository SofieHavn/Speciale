import sys
from pathlib import Path
from torch.utils.data import DataLoader

from tqdm import tqdm
sys.path.append(str(Path(__file__).resolve().parents[4]))

from src.modeling.data_processing.datasets import GBIF, HierarchicalTrainingDataset
from src.modeling.data_processing.preparation import GBIFPreparationStrategy
from pathlib import Path
import pandas as pd
from src.modeling.config import EXTERNAL_GBIF, GBIF_DATA_DIR

DOMAIN = "insects"
image_dir_path = Path(GBIF_DATA_DIR) / DOMAIN / "images"
hierarchy_path = Path(EXTERNAL_GBIF) / DOMAIN / "occurrences/second_filtering/occurrences_filtered_EUROPE_crop_list_fao_short.csv"
prepared_data_path = Path(GBIF_DATA_DIR) / DOMAIN / "prepared_data.csv"

# Create CropAndWeed dataset
strategy = GBIFPreparationStrategy(image_dir_path=str(image_dir_path), hierarchy_path=str(hierarchy_path), prepared_data_path=str(prepared_data_path))
dataset = GBIF(strategy=strategy)

mappings = dataset.strategy.get_label_mappings()

print(len(mappings["order"]))
print(len(mappings["family"]))
print(len(mappings["genus"]))
print(len(mappings["species"]))

print("Order mappings:", mappings["order"])

train_dataset = HierarchicalTrainingDataset(
    dataset,
    mappings
)

image, targets = train_dataset[0]
print(targets["order"])
print(targets["family"])
print(targets["genus"])
print(targets["species"])



# for sample in tqdm(trainloader):
#     images, hierarchy, bbox, image_path = sample
#     # Do something with the batch of samples

# df = pd.read_csv(prepared_data_path)
# print(df.head())


##
##trainset    = torchvision.datasets.ImageFolder(root='/data/Aircraft/train', transform=transform_train)
##trainloader = data.DataLoader(trainset, batch_size=BATCH_SIZE, shuffle=True, num_workers=16, drop_last = True)


# hierarchy_df = strategy.get_hierarchies()
# print(hierarchy_df.head())

# species_count = hierarchy_df["species"].value_counts()
# genus_count = hierarchy_df["genus"].value_counts()
# family_count = hierarchy_df["family"].value_counts()
# class_count = hierarchy_df["class"].value_counts()
# order_count = hierarchy_df["order"].value_counts()
# phylum_count = hierarchy_df["phylum"].value_counts()
# kingdom_count = hierarchy_df["kingdom"].value_counts()

# print("species_count: ", len(species_count))
# print("genus_count: ", len(genus_count))
# print("family_count: ", len(family_count))
# print("order_count: ", len(order_count))
# print("class_count: ", len(class_count))
# print("phylum_count: ", len(phylum_count))
# print("kingdom_count: ", len(kingdom_count))
