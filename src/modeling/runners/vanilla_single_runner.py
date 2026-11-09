# https://github.com/PRIS-CV/Fine-Grained-or-Not/blob/main/air/Airs_ours_resnet.py
import sys
import os
from pathlib import Path
from torch.utils.data import DataLoader
from torch.utils.data import Subset
import pandas as pd
sys.path.append(str(Path(__file__).resolve().parents[2]))
print("START RUNNER", flush=True)

import torch
print("TORCH IMPORTED", flush=True)

import torch.backends.cudnn as cudnn
import torch.optim as optim
import torchvision.transforms as transforms
import torchvision.models as models
print("TORCHVISION IMPORTED", flush=True)
import argparse

from config import HENDRIX_USERS, LOCAL_USER_PATHS
from modeling.data_processing.datasets import GBIF, Bjerge, IP102, HierarchicalTrainingDataset, CropAndWeed
from modeling.data_processing.preparation import GBIFPreparationStrategy, IP102PreparationStrategy, BjergePreparationStrategy, CropAndWeedPreparationStrategy
from modeling.models.vanilla_single import VanillaSingle
from modeling.models.simple_hierarchical import SimpleHierarchical
from modeling.train.vanilla_single_train import VanillaSingleTrainer
from modeling.utils import (
    filter_ood_samples,
    filter_unseen_species,
    filter_to_shared_classes,
    validate_train_val_data,
)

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
    "--skip_training",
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

parser.add_argument(
    "--test",
    action="store_true",
)
parser.add_argument(
    "--run-id",
    type=str,
    required=True,
    help="Unique identifier for the training run",
)

parser.add_argument(
    "--model",
    choices=["vanilla", "spicy"],
    required=True,
    help="Select dataset domain.",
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

hierarchy_path = DATA_DIR / "occurrences.csv"
train_image_dir_path = DATA_DIR / "split_images" / "train"
val_image_dir_path = DATA_DIR / "split_images" / "val"
test_image_dir_path = DATA_DIR / "split_images" / "test"
train_data_path = DATA_DIR / "train_moved.csv"
val_data_path = DATA_DIR / "val_moved.csv"
test_data_path = DATA_DIR / "test_moved.csv"
tree_file_path = DATA_DIR / "prediction_tree.json"  
output_dir = DATA_DIR / "analysis_results"
output_dir.mkdir(parents=True, exist_ok=True)

# TODO: flyt filer i ekstern drev
if args.test:
    if args.domain == "insects":
        bjerge_path_images = EXTERNAL_DIR / "bjerge/testNI"
        bjerge_path_hierarchy = EXTERNAL_DIR / "bjerge/bjerge2023_hierarchy_label.csv"
        ip102_path_images = EXTERNAL_DIR / "ip102/test"
        ip102_path_hierarchy = EXTERNAL_DIR / "ip102/IP102_hierarchy_all_matches.csv"
    if args.domain == "plants":
        cnw_path_bboxes = Path("/home/gdx888/cnw/bboxes/Scientific")
        cnw_path_images = Path("/home/gdx888/cnw2")
        cnw_path_hierarchy = Path("/home/gdx888/Speciale/data/cnw/cnw_hierarchy_label_crop_or_weed.csv")


test_datasets = {}
if args.test:
    if args.domain == "insects":
        test_datasets = {
            "Bjerge": {
                "image_dir": bjerge_path_images,
                "hierarchy_path": bjerge_path_hierarchy,
                "id_column": "scientific_label_id",
            },
            "IP102": {
                "image_dir": ip102_path_images,
                "hierarchy_path": ip102_path_hierarchy,
                "id_column": "label_id",
            }
        }
    if args.domain == "plants":
        test_datasets = {
            "cnw": {
                "image_dir": cnw_path_images,
                "hierarchy_path": cnw_path_hierarchy,
                "bboxes_path": cnw_path_bboxes,
                "id_column": "scientific_label_id",
            }
        }

    test_datasets["GBIF"] = {
        "image_dir": test_image_dir_path,
        "hierarchy_path": hierarchy_path,
        "id_column": "gbifID",
    }

validate_train_val_data(
    hierarchy_path,
    train_data_path,
    val_data_path,
    train_image_dir_path,
    val_image_dir_path,
    test_datasets=test_datasets,
)

#Data
print('==> Preparing data..')
transform_train = transforms.Compose([
    transforms.Resize(224), # the images should already have been resized to 224 on the short side, keeping aspect ratio
    transforms.RandomCrop(224, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
])

transform_val = transforms.Compose([
    transforms.Resize(224),
    transforms.CenterCrop(224),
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

if args.test:
    if args.domain == "insects":
        # IP102
        strategy_ip102 = IP102PreparationStrategy(str(ip102_path_images), str(ip102_path_hierarchy))
        dataset_ip102 = IP102(strategy_ip102)

        ip102_valid_idx = filter_unseen_species(dataset_ip102, mappings, "IP102")
        dataset_ip102_filtered = Subset(dataset_ip102, ip102_valid_idx)

        strategy_ip102_resize = IP102PreparationStrategy(
            str(ip102_path_images),
            str(ip102_path_hierarchy),
            transform_strategy="resize_and_crop",
        )
        dataset_ip102_resize = IP102(strategy_ip102_resize)
        dataset_ip102_resize_filtered = Subset(
            dataset_ip102_resize,
            ip102_valid_idx,
        )

        strategy_ip102_discard = IP102PreparationStrategy(
            str(ip102_path_images),
            str(ip102_path_hierarchy),
            transform_strategy="discard",
        )
        dataset_ip102_discard = IP102(strategy_ip102_discard)
        ip102_discard_valid_idx = filter_unseen_species(
            dataset_ip102_discard,
            mappings,
            "IP102 discard",
        )
        dataset_ip102_discard_filtered = Subset(
            dataset_ip102_discard,
            ip102_discard_valid_idx,
        )

        # Bjerge padding
        strategy_bjerge = BjergePreparationStrategy(str(bjerge_path_images), str(bjerge_path_hierarchy))
        dataset_bjerge = Bjerge(strategy_bjerge)

        bjerge_valid_idx = filter_unseen_species(dataset_bjerge, mappings, "Bjerge")
        dataset_bjerge_filtered = Subset(dataset_bjerge, bjerge_valid_idx)

        # Bjerge resize
        strategy_bjerge_resize = BjergePreparationStrategy(str(bjerge_path_images), str(bjerge_path_hierarchy), transform_strategy="resize_and_crop")
        dataset_bjerge_resize = Bjerge(strategy_bjerge_resize)

        dataset_bjerge_resize_filtered = Subset(dataset_bjerge_resize, bjerge_valid_idx)

        # Bjerge discard strategy remains disabled.
        # strategy_bjerge_discard = BjergePreparationStrategy(
        #     str(bjerge_path_images),
        #     str(bjerge_path_hierarchy),
        #     transform_strategy="discard",
        # )
        # dataset_bjerge_discard = Bjerge(strategy_bjerge_discard)
        # bjerge_discard_valid_idx = filter_unseen_species(
        #     dataset_bjerge_discard,
        #     mappings,
        #     "Bjerge discard",
        # )
        # dataset_bjerge_discard_filtered = Subset(
        #     dataset_bjerge_discard,
        #     bjerge_discard_valid_idx,
        # )
        # if len(dataset_bjerge_discard_filtered) == 0:
        #     raise ValueError(
        #         "No Bjerge samples remain after discarding images smaller than "
        #         "224px and filtering for known higher-level taxonomy."
        #     )

    if args.domain == "plants":
        strategy_cnw = CropAndWeedPreparationStrategy(str(cnw_path_bboxes), 
                                                      str(cnw_path_images),
                                                      str(cnw_path_hierarchy))
        dataset_cnw = CropAndWeed(strategy_cnw)

        #filter crop and weed
        cnw_valid_idx_filepath = Path("/home/gdx888/plants/cnw_valid_idx.csv")
        if os.path.exists(cnw_valid_idx_filepath):
            cnw_valid_idx = pd.read_csv(cnw_valid_idx_filepath).iloc[:, -1].tolist()
        else: 
            cnw_valid_idx = filter_unseen_species(dataset_cnw,mappings,"cnw")
            cnw_valid_idx_df = pd.DataFrame(cnw_valid_idx)
            cnw_valid_idx_df.to_csv(cnw_valid_idx_filepath)

        dataset_cnw_filtered = Subset(dataset_cnw, cnw_valid_idx)

        strategy_cnw_resize = CropAndWeedPreparationStrategy(
            str(cnw_path_bboxes),
            str(cnw_path_images),
            str(cnw_path_hierarchy),
            transform_strategy="resize_and_crop",
        )
        dataset_cnw_resize = CropAndWeed(strategy_cnw_resize)
        dataset_cnw_resize_filtered = Subset(
            dataset_cnw_resize,
            cnw_valid_idx,
        )

        strategy_cnw_discard = CropAndWeedPreparationStrategy(
            str(cnw_path_bboxes),
            str(cnw_path_images),
            str(cnw_path_hierarchy),
            transform_strategy="discard",
        )
        dataset_cnw_discard = CropAndWeed(strategy_cnw_discard)
        cnw_discard_valid_idx = filter_unseen_species(
            dataset_cnw_discard,
            mappings,
            "CNW discard",
        )
        dataset_cnw_discard_filtered = Subset(
            dataset_cnw_discard,
            cnw_discard_valid_idx,
        )
        
    strategy_gbif_test = GBIFPreparationStrategy(image_dir_path=str(test_image_dir_path), hierarchy_path=str(hierarchy_path), prepared_data_path=str(test_data_path))
    dataset_gbif_test = GBIF(strategy=strategy_gbif_test)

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

if args.test:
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

        h_test_dataset_bjerge_resize = HierarchicalTrainingDataset(
            dataset_bjerge_resize_filtered,
            mappings,
            transform=transform_val
        )

        testloader_bjerge_resize = DataLoader(
            h_test_dataset_bjerge_resize,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=args.num_workers,
            drop_last=False
        )

        # Discard strategy loader, disabled for this run.
        # h_test_dataset_bjerge_discard = HierarchicalTrainingDataset(
        #     dataset_bjerge_discard_filtered,
        #     mappings,
        #     transform=transform_val,
        # )
        # testloader_bjerge_discard = DataLoader(
        #     h_test_dataset_bjerge_discard,
        #     batch_size=BATCH_SIZE,
        #     shuffle=False,
        #     num_workers=args.num_workers,
        #     drop_last=False,
        # )

        h_test_dataset_ip102 = HierarchicalTrainingDataset(
            dataset_ip102_filtered,
            mappings,
            transform=transform_val
        )

        testloader_ip102 = DataLoader(
            h_test_dataset_ip102,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=args.num_workers,
            drop_last=False
        )

        h_test_dataset_ip102_resize = HierarchicalTrainingDataset(
            dataset_ip102_resize_filtered,
            mappings,
            transform=transform_val,
        )
        testloader_ip102_resize = DataLoader(
            h_test_dataset_ip102_resize,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=args.num_workers,
            drop_last=False,
        )

        h_test_dataset_ip102_discard = HierarchicalTrainingDataset(
            dataset_ip102_discard_filtered,
            mappings,
            transform=transform_val,
        )
        testloader_ip102_discard = DataLoader(
            h_test_dataset_ip102_discard,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=args.num_workers,
            drop_last=False,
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

        h_test_dataset_cnw_resize = HierarchicalTrainingDataset(
            dataset_cnw_resize_filtered,
            mappings,
            transform=transform_val,
        )
        testloader_cnw_resize = DataLoader(
            h_test_dataset_cnw_resize,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=args.num_workers,
            drop_last=False,
        )

        h_test_dataset_cnw_discard = HierarchicalTrainingDataset(
            dataset_cnw_discard_filtered,
            mappings,
            transform=transform_val,
        )
        testloader_cnw_discard = DataLoader(
            h_test_dataset_cnw_discard,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=args.num_workers,
            drop_last=False,
        )
    
    h_test_dataset_gbif = HierarchicalTrainingDataset(
            dataset_gbif_test,
            mappings,
            transform=transform_val
        )
        
    testloader_gbif = DataLoader(
            h_test_dataset_gbif,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=args.num_workers,
            drop_last=False
        )

test_bjerge_species_loader = None
if args.test:
    if args.domain == "insects":
        # Bjerge
        test_bjerge_species_indices = filter_to_shared_classes(
            dataset_gbif_test,
            dataset_bjerge,
            mappings,
            dataset_name="Test species represented in Bjerge",
        )
        if not test_bjerge_species_indices:
            raise ValueError(
                "No test samples have species present in the Bjerge dataset."
            )
        test_bjerge_species_dataset = Subset(
            h_test_dataset_gbif,
            test_bjerge_species_indices,
        )
        test_bjerge_species_loader = DataLoader(
            test_bjerge_species_dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=args.num_workers,
            drop_last=False,
        )

        # ip102
        test_ip102_species_indices = filter_to_shared_classes(
            dataset_gbif_test,
            dataset_ip102,
            mappings,
            dataset_name="Test species represented in IP102",
        )

        if not test_ip102_species_indices:
            raise ValueError(
                "No test samples have species present in the IP102 dataset."
            )
        
        test_ip102_species_dataset = Subset(
            h_test_dataset_gbif,
            test_ip102_species_indices,
        )
        test_ip102_species_loader = DataLoader(
            test_ip102_species_dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=args.num_workers,
            drop_last=False,
        )

    if args.domain == "plants":
        # crop and weed 
        test_cnw_species_indices = filter_to_shared_classes(
            dataset_gbif_test,
            dataset_cnw,
            mappings,
            dataset_name="Test species represented in cnw",
        )
        
        if not test_cnw_species_indices:
            raise ValueError(
                "No test samples have species present in the cnw dataset."
            )
        
        test_cnw_species_dataset = Subset(
            h_test_dataset_gbif,
            test_cnw_species_indices,
        )
        test_cnw_species_loader = DataLoader(
            test_cnw_species_dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=args.num_workers,
            drop_last=False,
        )


print("Size of training dataset: ", len(h_train_dataset))
print("Size of validation dataset: ", len(h_val_dataset))

if args.test:
    if args.domain == "insects":
        print("Size of test dataset (Bjerge): ", len(h_test_dataset_bjerge))
        print("Size of test dataset (IP102): ", len(h_test_dataset_ip102))
        print("Size of test dataset (IP102 resize): ", len(h_test_dataset_ip102_resize))
        print("Size of test dataset (IP102 discard): ", len(h_test_dataset_ip102_discard))
        print("Size of test dataset (Bjerge resize): ", len(h_test_dataset_bjerge_resize))
        #print("Size of test dataset (Bjerge discard): ", len(h_test_dataset_bjerge_discard))

        print("Size of GBIF test data (Bjerge species): ", len(test_bjerge_species_dataset))
        print("Size of GBIF test data (IP102 species): ", len(test_ip102_species_dataset))

    if args.domain == "plants":
        print("Size of test dataset (cnw): ", len(h_test_dataset_cnw))
        print("Size of test dataset (cnw resize): ", len(h_test_dataset_cnw_resize))
        print("Size of test dataset (cnw discard): ", len(h_test_dataset_cnw_discard))
        print("Size of GBIF test data (cnw species): ", len(test_cnw_species_dataset))
    
    print("Size of test dataset: ", len(h_test_dataset_gbif))

print('==> Building model..')

model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)

use_cuda = torch.cuda.is_available()
device = torch.device("cuda" if use_cuda else "cpu")
print(f"CUDA available: {use_cuda}", flush=True)
print(f"Using device: {device}", flush=True)

if use_cuda:
    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

if args.model == "vanilla":
    model = VanillaSingle(model, class_counts_dict)
    model = model.to(device)
    model_name = "vanilla_single"

if args.model == "spicy":
    model = SimpleHierarchical(model, class_counts_dict, feature_size=512)
    model = model.to(device)
    model_name = "simple_hierarchical"


checkpoint_dir = DATA_DIR / "checkpoints" / model_name
output_dir = DATA_DIR / "analysis_results" / model_name
output_dir.mkdir(parents=True, exist_ok=True)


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
    prediction_tree=prediction_tree,
    run_id=args.run_id
)

training_history = []

if not args.skip_training:
    # TRAIN
    training_history = trainer.fit(trainloader, valloader, args.resume_epoch)
    evaluate_at, training_history = trainer.load_for_evaluation()
    print("Training completed. Evaluating at epoch:", evaluate_at)
else:
    print("Skipping training. Evaluating at epoch:", args.evaluate_at_epoch)
    evaluate_at, training_history = trainer.load_for_evaluation(args.evaluate_at_epoch)

# VALIDATION
print("Evaluating on validation set")
val_history = trainer.evaluate(valloader, evaluate_at)

test_subset_histories = {}
if args.domain == "insects":
    if test_bjerge_species_loader is not None:
        print("Evaluating on test subset with Bjerge species")
        test_subset_histories["bjerge_species"] = trainer.evaluate(
            test_bjerge_species_loader,
            evaluate_at,
        )

    if test_ip102_species_loader is not None:
        print("Evaluating on test subset with IP102 species")
        test_subset_histories["ip102_species"] = trainer.evaluate(
            test_ip102_species_loader,
            evaluate_at,
        )
if args.domain == "plants":
    if test_cnw_species_loader is not None:
        print("Evaluating on test subset with cnw species")
        test_subset_histories["cnw_species"] = trainer.evaluate(
            test_cnw_species_loader,
            evaluate_at,
        )

# ANALYZE
if args.analyze:
    print("\nRunning model analysis...")
    results = trainer.analyze(valloader)
    trainer.save_analysis(results, mappings, output_dir, "val")
    if args.test:
        if args.domain == "insects":
            bjerge_results = trainer.analyze(testloader_bjerge)
            bjerge_resize_results = trainer.analyze(testloader_bjerge_resize)
            ip102_results = trainer.analyze(testloader_ip102)

            trainer.save_analysis(bjerge_results, mappings, output_dir, "bjerge_test")
            trainer.save_analysis(
                bjerge_resize_results,
                mappings,
                output_dir,
                "bjerge_resize_test",
            )
            # Discard strategy analysis, disabled for this run.
            # bjerge_discard_results = trainer.analyze(testloader_bjerge_discard)
            # trainer.save_analysis(
            #     bjerge_discard_results,
            #     mappings,
            #     output_dir,
            #     "bjerge_discard_test",
            # )
            trainer.save_analysis(ip102_results, mappings, output_dir, "ip102_test")
            ip102_resize_results = trainer.analyze(testloader_ip102_resize)
            trainer.save_analysis(
                ip102_resize_results,
                mappings,
                output_dir,
                "ip102_resize_test",
            )
            ip102_discard_results = trainer.analyze(testloader_ip102_discard)
            trainer.save_analysis(
                ip102_discard_results,
                mappings,
                output_dir,
                "ip102_discard_test",
            )
        if args.domain == "plants":
            cnw_results = trainer.analyze(testloader_cnw)
            trainer.save_analysis(cnw_results, mappings, output_dir, "cnw_test")
            cnw_resize_results = trainer.analyze(testloader_cnw_resize)
            trainer.save_analysis(
                cnw_resize_results,
                mappings,
                output_dir,
                "cnw_resize_test",
            )
            cnw_discard_results = trainer.analyze(testloader_cnw_discard)
            trainer.save_analysis(
                cnw_discard_results,
                mappings,
                output_dir,
                "cnw_discard_test",
            )

        gbif_test_results = trainer.analyze(testloader_gbif)
        trainer.save_analysis(gbif_test_results, mappings, output_dir, "gbif_test")

# TEST
test_histories = {}
if args.test:
    if args.domain == "insects":
        test_loaders = {
            "bjerge": testloader_bjerge,
            "bjerge_resize": testloader_bjerge_resize,
            # "bjerge_discard": testloader_bjerge_discard,
            "ip102": testloader_ip102,
            "ip102_resize": testloader_ip102_resize,
            "ip102_discard": testloader_ip102_discard,
        }
    
    if args.domain == "plants":
        test_loaders = {
            "cnw": testloader_cnw,
            "cnw_resize": testloader_cnw_resize,
            "cnw_discard": testloader_cnw_discard,
        }

    test_loaders["gbif"] = testloader_gbif

    for dataset_key, test_loader in test_loaders.items():
        print(f"Evaluating on {dataset_key} test set")
        test_histories[dataset_key] = trainer.evaluate(test_loader, evaluate_at)

trainer.save_evaluation_histories(
    val_history,
    training_history,
    evaluate_at,
    output_dir,
    test_histories=test_histories,
    test_subset_histories=test_subset_histories,
)
