import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[3]))

from modeling.data_processing.datasets import GBIF, HierarchicalTrainingDataset
from modeling.data_processing.preparation import GBIFPreparationStrategy
from config import EXTERNAL_GBIF, GBIF_DATA_DIR

DOMAIN = "plants"
image_dir_path = Path("/Users/sofiehavn/Desktop/hendrix/plants/test_1000_v2")
#hierarchy_path = Path("/Users/sofiehavn/Desktop/hendrix/plants/occurrences.csv")
hierarchy_path = Path("/Users/sofiehavn/Desktop/ThingsForCluster/plants/occurrences.csv")

prepared_data_path = Path("/Users/sofiehavn/Desktop/hendrix/plants/prepared_data.csv")

# Create CropAndWeed dataset
strategy = GBIFPreparationStrategy(image_dir_path=str(image_dir_path), hierarchy_path=str(hierarchy_path), prepared_data_path=str(prepared_data_path))
dataset = GBIF(strategy=strategy)

mappings = dataset.strategy.get_label_mappings()
counts = dataset.strategy.get_class_counts()

#NOTE: mener vi fjernede order da det er det samme for dem alle sammen... 
#NOTE: plante occurence.csv har ihvertfald ikke det taxonomiske niveau
#print(counts)
#print(counts['order'])

# print(f"#Orders: {len(mappings['order'])}")
# print(f"#Families: {len(mappings['family'])}")
# print(f"#Genus: {len(mappings['genus'])}")
# print(f"#Species: {len(mappings['species'])}")

# train_dataset = HierarchicalTrainingDataset(
#     dataset,
#     mappings
# )

# image, targets = train_dataset[1]
# idx_to_name = {
#     level: {v: k for k, v in mapping.items()}
#     for level, mapping in mappings.items()
# }

# print("Order:", idx_to_name["order"].get(targets["order"]))
# print("Family:", idx_to_name["family"].get(targets["family"]))
# print("Genus:", idx_to_name["genus"].get(targets["genus"]))
# print("Species:", idx_to_name["species"].get(targets["species"]))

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
