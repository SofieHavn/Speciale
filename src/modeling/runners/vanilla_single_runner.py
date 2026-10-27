# https://github.com/PRIS-CV/Fine-Grained-or-Not/blob/main/air/Airs_ours_resnet.py
import sys
import os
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

from config import EXTERNAL_GBIF, HENDRIX_USERS, LOCAL_USER_PATHS
from modeling.data_processing.datasets import GBIF, Bjerge, IP102, HierarchicalTrainingDataset, CropAndWeed
from modeling.data_processing.preparation import GBIFPreparationStrategy, IP102PreparationStrategy, BjergePreparationStrategy, CropAndWeedPreparationStrategy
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
    "--domain",
    choices=["plants", "insects"],
    required=True,
    help="Select dataset domain.",
)

parser.add_argument(
    "--epochs",
    type=int,
    default=100,
)
parser.add_argument(
    "--num_workers",
    type=int,
    default=4,
    help="Number of worker processes used by each data loader.",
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

parser.add_argument(
    "--analyze",
    action="store_true",
    default=False
)

args = parser.parse_args()
BATCH_SIZE = 8 if args.environment == "local" else 64
NUM_EPOCHS = args.epochs

if args.environment == "local":
    DATA_DIR = Path(
        LOCAL_USER_PATHS[args.domain]
    )
    EXTERNAL_DIR = Path("/Volumes/Ekstern/Speciale/data/")
else:
    DATA_DIR = Path("/home") / HENDRIX_USERS[args.domain] / args.domain
    EXTERNAL_DIR =  Path("/home") / HENDRIX_USERS[args.domain]

checkpoint_dir = DATA_DIR / "checkpoints" / "vanilla_single"
hierarchy_path = DATA_DIR / "occurrences.csv"
train_image_dir_path = DATA_DIR / "split_images" / "train"
val_image_dir_path = DATA_DIR / "split_images" / "val"
train_data_path = DATA_DIR / "train_moved.csv"
val_data_path = DATA_DIR / "val_moved.csv"
tree_file_path = DATA_DIR / "prediction_tree.json"  
output_dir = DATA_DIR / "analysis_results"
output_dir.mkdir(parents=True, exist_ok=True)

# TODO: flyt filer i ekstern drev
if args.domain == "insects":
  bjerge_path_images = EXTERNAL_DIR / "bjerge/testNI"
  bjerge_path_hierarchy = EXTERNAL_DIR / "bjerge/bjerge2023_hierarchy_label.csv"
  ip102_path_images = EXTERNAL_DIR / "ip102/test"
  ip102_path_hierarchy = EXTERNAL_DIR / "ip102/IP102_hierarchy_all_matches.csv"

# todo: skriv de rigitge file paths 
if args.domain == "plants":
    crop_and_weed_bbox_path = Path("/home/gdx888/cnw/bboxes/Scientific") 
    crop_and_weed_path_images =  Path("/home/gdx888/cnw2") 
    crop_and_weed_path_hiarchy =  Path("/home/gdx888/Speciale/data/cnw/cnw_hierarchy_label_crop_or_weed.csv")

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

if args.domain == "insects":
    strategy_ip102 = IP102PreparationStrategy(str(ip102_path_images), str(ip102_path_hierarchy))
    dataset_ip102 = IP102(strategy_ip102)

    # Filter IP102
    ip102_valid_idx = filter_ood_samples(dataset_ip102, mappings, "IP102")
    dataset_ip102_filtered = Subset(dataset_ip102, ip102_valid_idx)
    print(f"No OODs: Using {len(dataset_ip102_filtered)} samples out of {len(dataset_ip102)}")

    strategy_bjerge = BjergePreparationStrategy(str(bjerge_path_images), str(bjerge_path_hierarchy))
    dataset_bjerge = Bjerge(strategy_bjerge)

    # Filter Bjerge
    bjerge_valid_idx = filter_ood_samples(dataset_bjerge, mappings, "Bjerge")
    dataset_bjerge_filtered = Subset(dataset_bjerge, bjerge_valid_idx)
    print(f"No OODs: Using {len(dataset_bjerge_filtered)} samples out of {len(dataset_bjerge)}")

if args.domain == "plants":
    srategy_cnw = CropAndWeedPreparationStrategy(str(crop_and_weed_bbox_path),str(crop_and_weed_path_images), str(crop_and_weed_path_hiarchy))
    dataset_cnw = CropAndWeed(strategy=srategy_cnw)

    filtered_csv_path = "cnw_valid_indices.csv"

    # Check if filtered indices already exist
    if os.path.exists(filtered_csv_path):
        print("Loading existing filtered indices...")
        cnw_valid_idx = pd.read_csv(filtered_csv_path)["index"].tolist()

    # Filter Crop and Weed 
    #cnw_valid_idx = filter_ood_samples(dataset_cnw, mappings, "CNW")
    else:
        print("Filtering OOD samples...")
        cnw_valid_idx = filter_ood_samples(dataset_cnw, mappings, "CNW")

        # Save filtered indices
        pd.DataFrame({
            "index": cnw_valid_idx
        }).to_csv(filtered_csv_path, index=False)





    dataset_cnw_filtered =  Subset(dataset_cnw, cnw_valid_idx)
    print(f"No OODs: Using {len(dataset_cnw_filtered)} samples out of {len(dataset_cnw)}")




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
    num_workers=args.num_workers,
    drop_last=True
)

valloader = DataLoader(
    h_val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=args.num_workers,
    drop_last=False
)

#TODO: Test
if args.domain == "insects":
    h_test_dataset_bjerge = HierarchicalTrainingDataset(
        dataset_bjerge_filtered,
        mappings, 
        transform=transform_val
    )

    testloader_bjerge = DataLoader(
        h_test_dataset_bjerge,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=args.num_workers,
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
        num_workers=args.num_workers,
        drop_last=False
    )
if args.domain == "plants":
    h_test_dataset_cnw = HierarchicalTrainingDataset(
            dataset_cnw_filtered,
            mappings, 
            transform=transform_val
        )
    
    testloader_cnw = DataLoader(
            h_test_dataset_cnw,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=args.num_workers,
            drop_last=False
        )


print("Size of training dataset: ", len(h_train_dataset))
print("Size of validation dataset: ", len(h_val_dataset))
if args.domain == "insects":
    print("Size of test dataset (Bjerge): ", len(h_test_dataset_bjerge))
    print("Size of test dataset (IP102): ", len(h_test_dataset_ip102))
if args.domain == "plants":
    print("Size of test dataset (CNW): ", len(h_test_dataset_cnw))

    
    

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




training_history = []

if not args.evaluate_only:
    history = trainer.fit(trainloader, valloader, args.resume_epoch)
    training_history = history
else:
    print("Skipping training")

    if args.evaluate_at_epoch is None:
        # Find the latest best checkpoint
        checkpoints = list(checkpoint_dir.glob("best_checkpoint_epoch_*.pt"))

        if not checkpoints:
            raise FileNotFoundError("No best checkpoint found")

        best_checkpoint = max(
            checkpoints,
            key=lambda p: int(p.stem.split("_")[-1])
        )

        evaluate_at = int(best_checkpoint.stem.split("_")[-1])

        checkpoint = torch.load(
            best_checkpoint,
            map_location=device,
            weights_only=True
        )

        model.load_state_dict(checkpoint["model_state_dict"])

        history_checkpoints = list(checkpoint_dir.glob("checkpoint_epoch_*.pt"))
        history_checkpoints.extend(checkpoint_dir.glob("best_checkpoint_epoch_*.pt"))
        latest_history_checkpoint = max(
            history_checkpoints,
            key=lambda path: int(path.stem.split("_")[-1])
        )
        if latest_history_checkpoint == best_checkpoint:
            history_checkpoint = checkpoint
        else:
            history_checkpoint = torch.load(
                latest_history_checkpoint,
                map_location=device,
                weights_only=True
            )
        training_history = history_checkpoint.get("history", [])
        print(f"Loaded best checkpoint from epoch {evaluate_at}")

    else:
        evaluate_at = args.evaluate_at_epoch

        print(f"Loading checkpoint from epoch {evaluate_at}")

        loaded = trainer._check_checkpoint(args.evaluate_at_epoch - 1)

        if not loaded:
            raise FileNotFoundError(
                f"No checkpoint found for epoch {args.evaluate_at_epoch}"
    )
        training_history = trainer.history

# Determine the epoch number for printing
if not args.evaluate_only:
    evaluate_at = args.epochs
# Run the final evaluation on val

# Run evaluation on test sets
#test_history = trainer.evaluate(testloader_bjerge, evaluate_at)

if args.analyze:
    print("\nRunning model analysis...")
    results = trainer.analyze(valloader)
    val_history = results["metrics"]

    for level, df in results["analysis"]["classes"].items():

        #TODO er ikke helt sikker på det her er rigtigt
        id_to_name = {idx: name for name, idx in mappings[level].items()}
        df["class_name"] = df["class_id"].map(id_to_name)
        df.to_csv(
            output_dir / f"{level}_performance.csv",
            index=False
        )

        hard_classes = (
            df[df["support"] > 0]
            .sort_values("f1")
            .head(20)
        )

        hard_classes.to_csv(
            output_dir / f"{level}_hard_classes.csv",
            index=False
        )

        print(f"\n{level.upper()} - Hardest classes")
        print(hard_classes.to_string(index=False))

    # Confusion matrix for the 20 hardest species
    species_df = results["analysis"]["classes"]["species"]

    hardest_species = (
        species_df[species_df["support"] > 0]
        .sort_values("f1")
        .head(20)["class_id"]
        .tolist()
    )

    cm = results["analysis"]["confusion"]["species"]

    cm_top20 = cm.loc[hardest_species, hardest_species]
    id_to_name = {
        idx: name for name, idx in mappings["species"].items()
    }

    cm_top20 = cm_top20.rename(
        index=id_to_name,
        columns=id_to_name
    )
    cm_top20.to_csv(
        output_dir / "species_confusion_top20.csv"
    )
    # Save misclassified species with image paths
    mistakes = results["analysis"]["misclassifications"].copy()

    id_to_name = {
        idx: name for name, idx in mappings["species"].items()
    }

    mistakes["true_species"] = mistakes["true_class_id"].map(id_to_name)
    mistakes["predicted_species"] = mistakes["predicted_class_id"].map(id_to_name)
    correct_examples = results["analysis"]["correct_examples"].copy()
    correct_examples["true_species"] = correct_examples["true_class_id"].map(id_to_name)
    mistakes.to_csv(
        output_dir / "species_misclassifications.csv",
        index=False
    )
    correct_examples.to_csv(
        output_dir / "species_correct_examples.csv",
        index=False
    )
    
    print(f"\nAnalysis saved to: {output_dir}")
else:
    print("Evaluating on validation set")
    val_history = trainer.evaluate(valloader, evaluate_at)
    

if args.domain == "insects":
  # Run evaluation on test sets
  print("Evaluating on Bjerge test set")
  test_history_bjerge = trainer.evaluate(testloader_bjerge, evaluate_at)

  print("Evaluating on IP102 test set")
  test_history_ip102 = trainer.evaluate(testloader_ip102, evaluate_at)

if args.domain == "plants":
  print("Evaluating on CNW scientific dataset")
  test_history_cnw = trainer.evaluate(testloader_cnw, evaluate_at)

    


def to_number(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().item()
    if hasattr(value, "item"):
        return value.item()
    return value


if "val" in val_history:
    val_metrics = val_history["val"]
    validation_epoch = to_number(val_history.get("epoch", evaluate_at - 1)) + 1
else:
    val_metrics = val_history
    validation_epoch = evaluate_at

val_history_rows = [{
    "epoch": validation_epoch,
    **{name: to_number(value) for name, value in val_metrics.items()},
}]

loss_history_rows = [
    {
        "epoch": to_number(entry["epoch"]) + 1,
        "train_loss": to_number(entry["train"]["loss"]),
        "val_loss": to_number(entry["val"]["loss"]),
    }
    for entry in training_history
]

pd.DataFrame(val_history_rows).to_csv(
    output_dir / "val_history.csv",
    index=False
)

pd.DataFrame(
    loss_history_rows,
    columns=["epoch", "train_loss", "val_loss"],
).to_csv(output_dir / "loss_history.csv", index=False)

if args.domain == "insects":
    for history_row, file_name in [
        (test_history_bjerge, "test_history_bjerge.csv"),
        (test_history_ip102, "test_history_ip102.csv"),
    ]:
        test_metrics = history_row.get("val", history_row)
        test_row = {
            "epoch": to_number(history_row.get("epoch", evaluate_at - 1)) + 1,
            **{name: to_number(value) for name, value in test_metrics.items()},
        }
        pd.DataFrame([test_row]).to_csv(
            output_dir / file_name,
            index=False
        )
if args.domain == "plants":
    for history_row, file_name in [
        (test_history_cnw, "test_history_cnw.csv"),
    ]:
        test_metrics = history_row.get("val", history_row)
        test_row = {
            "epoch": to_number(history_row.get("epoch", evaluate_at - 1)) + 1,
            **{name: to_number(value) for name, value in test_metrics.items()},
        }
        pd.DataFrame([test_row]).to_csv(
            output_dir / file_name,
            index=False
        )
    


print(f"Evaluation histories saved to: {output_dir}")
