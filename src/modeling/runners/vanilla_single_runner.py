# https://github.com/PRIS-CV/Fine-Grained-or-Not/blob/main/air/Airs_ours_resnet.py

import sys
from pathlib import Path
from torch.utils.data import DataLoader
import pandas as pd
from torch.utils.data import Subset


from tqdm import tqdm
sys.path.append(str(Path(__file__).resolve().parents[2]))
print("START RUNNER", flush=True)

import torch
print("TORCH IMPORTED", flush=True)

import torch.backends.cudnn as cudnn
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
import torchvision.models as models
from torch.utils.data import DataLoader
print("TORCHVISION IMPORTED", flush=True)
import argparse

from config import EXTERNAL_GBIF
from modeling.data_processing.datasets import GBIF, Bjerge, IP102, HierarchicalTrainingDataset
from modeling.data_processing.preparation import GBIFPreparationStrategy, IP102PreparationStrategy, BjergePreparationStrategy
from modeling.models.vanilla_single import VanillaSingle
from modeling.train.vanilla_single_train import VanillaSingleTrainer
from modeling.utils import filter_ood_samples

#os.environ["CUDA_VISIBLE_DEVICES"] = "5"
# BATCH_SIZE = 64
# #Hidden_Number = 600
# NUM_EPOCHS = 100

parser = argparse.ArgumentParser()

parser.add_argument(
    "--environment",
    choices=["local", "hendrix"],
    required=True,
)

parser.add_argument(
    "--epochs",
    type=int,
    default=100,
)

parser.add_argument(
    "--evaluate_only",
    action='store_true',
    default=False
)

parser.add_argument(
    "--resume_epoch",
    type=int,
    default=None
)

parser.add_argument(
    "--evaluate_at_epoch",
    type=int,
    default=None
)

args = parser.parse_args()
BATCH_SIZE = 8 if args.environment == "local" else 64
NUM_EPOCHS = args.epochs

if args.environment == "local":
    DATA_DIR = Path(
        "/Users/linneaandersen/Dev/speciale/Speciale/data/gbif/insects"
    )
    EXTERNAL_DIR = Path(
        "/Volumes/Ekstern/Speciale/data/"
    )

else:
    DATA_DIR = Path(
        "/home/wzp568/insects"
    )
    EXTERNAL_DIR = DATA_DIR

checkpoint_dir = DATA_DIR / "checkpoints" / "vanilla_single"
hierarchy_path = DATA_DIR / "occurrences.csv"
train_image_dir_path = DATA_DIR / "split_images" / "train"
val_image_dir_path = DATA_DIR / "split_images" / "val"
train_data_path = DATA_DIR / "train_moved.csv"
val_data_path = DATA_DIR / "val_moved.csv"
tree_file_path = DATA_DIR / "prediction_tree.json"
bjerge_path_images = EXTERNAL_DIR / "bjerge/hierarchicalTest/testNI/"
bjerge_path_hierarchy = EXTERNAL_DIR / "bjerge/hierarchicalTest/bjerge2023_hierarchy_label.csv"
ip102_path_images = EXTERNAL_DIR / "ip102/IP102/classification/test"
ip102_path_hierarchy = EXTERNAL_DIR / "ip102/IP102/IP102_hierarchy_all_matches.csv"

print("\n=== DATA PATH CHECK ===", flush=True)

paths = {
    "Hierarchy CSV": hierarchy_path,
    "Train CSV": train_data_path,
    "Val CSV": val_data_path,
    "Train image directory": train_image_dir_path,
    "Val image directory": val_image_dir_path,
}

for name, path in paths.items():
    print(f"{name}: {path}", flush=True)

    if not path.exists():
        raise FileNotFoundError(f"{name} does not exist: {path}")

print("All paths exist!", flush=True)

print("\n=== TRAIN / VAL CSV CHECK ===", flush=True)

train_df = pd.read_csv(train_data_path)
val_df = pd.read_csv(val_data_path)

for name, df in [("TRAIN", train_df), ("VAL", val_df)]:
    print(f"\n{name}:", flush=True)
    print(f"Rows: {len(df)}", flush=True)
    print(f"Columns: {df.columns.tolist()}", flush=True)
    print(df[["gbifID", "image_path"]].head(3).to_string(index=False), flush=True)

    required_columns = {"gbifID", "image_path"}
    if not required_columns.issubset(df.columns):
        raise ValueError(f"{name} is missing required columns")

    if df.empty:
        raise ValueError(f"{name} CSV is empty")

train_ids = set(train_df["gbifID"])
val_ids = set(val_df["gbifID"])

overlap = train_ids & val_ids

print(f"\nOverlapping gbifIDs: {len(overlap)}", flush=True)

if overlap:
    raise ValueError(f"Train and val overlap on {len(overlap)} gbifIDs")

print("Train/val CSV checks passed!", flush=True)

#Data
print('==> Preparing data..')
transform_train = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.RandomCrop(224, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
])

transform_val = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
])
print("PREPARING DATASETS", flush=True)

# NOTE: mappings and prediction tree is valid for the whole gbif dataset
strategy_train = GBIFPreparationStrategy(image_dir_path=str(train_image_dir_path), hierarchy_path=str(hierarchy_path), prepared_data_path=str(train_data_path))
dataset_train = GBIF(strategy=strategy_train)
prediction_tree = strategy_train.get_prediction_tree(tree_file_path)

strategy_val = GBIFPreparationStrategy(image_dir_path=str(val_image_dir_path), hierarchy_path=str(hierarchy_path), prepared_data_path=str(val_data_path))
dataset_val = GBIF(strategy=strategy_val)

mappings = dataset_train.strategy.get_label_mappings()
class_counts_dict = dataset_train.strategy.get_class_counts()

# TODO: Test on IP102 - implement 'get_class_counts', 'get_label_mappings'
strategy_ip102 = IP102PreparationStrategy(str(ip102_path_images), str(ip102_path_hierarchy))
dataset_ip102 = IP102(strategy_ip102)

# Filter IP102
ip102_valid_idx = filter_ood_samples(dataset_ip102, mappings, "IP102")
dataset_ip102_filtered = Subset(dataset_ip102, ip102_valid_idx)
print(f"No OODs: Using {len(dataset_ip102_filtered)} samples out of {len(dataset_ip102)}")


# TODO: Test on Bjerge - implement 'get_class_counts', 'get_label_mappings'
strategy_bjerge = BjergePreparationStrategy(str(bjerge_path_images), str(bjerge_path_hierarchy))
dataset_bjerge = Bjerge(strategy_bjerge)

# Filter Bjerge
bjerge_valid_idx = filter_ood_samples(dataset_bjerge, mappings, "Bjerge")
dataset_bjerge_filtered = Subset(dataset_bjerge, bjerge_valid_idx)
print(f"No OODs: Using {len(dataset_bjerge_filtered)} samples out of {len(dataset_bjerge)}")



h_train_dataset = HierarchicalTrainingDataset(
    dataset_train,
    mappings,
    transform=transform_train
)

h_val_dataset = HierarchicalTrainingDataset(
    dataset_val,
    mappings,
    transform=transform_val
)

trainloader = DataLoader(
    h_train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    drop_last=True
)

valloader = DataLoader(
    h_val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    drop_last=False
)

#TODO: Test
h_test_dataset_bjerge = HierarchicalTrainingDataset(
    dataset_bjerge_filtered,
    mappings, # will these work?
    transform=transform_val
)

testloader_bjerge = DataLoader(
    h_test_dataset_bjerge,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    drop_last=False
)

h_test_dataset_ip102 = HierarchicalTrainingDataset(
    dataset_ip102_filtered,
    mappings, # will these work?
    transform=transform_val
)

testloader_ip102 = DataLoader(
    h_test_dataset_ip102,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    drop_last=False
)

print("Size of training dataset: ", len(h_train_dataset))
print("Size of validation dataset: ", len(h_val_dataset))
#print("Size of test dataset (Bjerge): ", len(h_test_dataset_bjerge))

print('==> Building model..')

model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)

use_cuda = torch.cuda.is_available()
device = torch.device("cuda" if use_cuda else "cpu")
print(f"CUDA available: {use_cuda}", flush=True)
print(f"Using device: {device}", flush=True)

if use_cuda:
    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

model = VanillaSingle(model, class_counts_dict)
model = model.to(device)

#print(model)

optimizer = optim.SGD(
    [
        {"params": model.order_classifier.parameters(), "lr": 0.1},
        {"params": model.family_classifier.parameters(), "lr": 0.1},
        {"params": model.genus_classifier.parameters(), "lr": 0.1},
        {"params": model.species_classifier.parameters(), "lr": 0.1},
        {"params": model.feature_projection.parameters(), "lr": 0.1},
        {"params": model.features.parameters(), "lr": 0.01},
    ],
    momentum=0.9,
    weight_decay=5e-4,
)


if use_cuda:
    cudnn.benchmark = True

trainer = VanillaSingleTrainer(
    model,
    optimizer,
    num_epochs=NUM_EPOCHS,
    checkpoint_dir=checkpoint_dir,
    prediction_tree=prediction_tree
)

if not args.evaluate_only:
    # This handles loading the checkpoint internally if args.resume_epoch is passed
    history = trainer.fit(trainloader, valloader, args.resume_epoch)
else:
    print("Skipping training")
    # If we are ONLY evaluating, we MUST load the weights first!
    if args.evaluate_at_epoch is None:
        raise ValueError("Must specify --evaluate_at_epoch when using --evaluate_only")
    
    print(f"Loading checkpoint for evaluation at epoch {args.evaluate_at_epoch}...")
    trainer._check_checkpoint(args.evaluate_at_epoch)

# Determine the epoch number for printing
evaluate_at = args.evaluate_at_epoch if args.evaluate_at_epoch is not None else args.epochs

# Run the final evaluation on val
print("Evaluating on validation set")
val_history = trainer.evaluate(valloader, evaluate_at)

# Run evaluation on test sets
print("Evaluating on Bjerge test set")
test_history_bjerge = trainer.evaluate(testloader_bjerge, evaluate_at)

print("Evaluating on IP102 test set")
test_history_ip102 = trainer.evaluate(testloader_ip102, evaluate_at)
