# https://github.com/PRIS-CV/Fine-Grained-or-Not/blob/main/air/Airs_ours_resnet.py

import sys
from itertools import islice
from pathlib import Path
from torch.utils.data import DataLoader

from tqdm import tqdm
sys.path.append(str(Path(__file__).resolve().parents[2]))

import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
import torchvision.models as models
from torch.utils.data import DataLoader

from config import EXTERNAL_GBIF
from modeling.data_processing.datasets import GBIF, HierarchicalTrainingDataset
from modeling.data_processing.preparation import GBIFPreparationStrategy
from modeling.models.vanilla_single import VanillaSingle
from modeling.train.vanilla_single_train import VanillaSingleTrainer

#os.environ["CUDA_VISIBLE_DEVICES"] = "5"

BATCH_SIZE = 64
#Hidden_Number = 600
NUM_EPOCHS = 10

#Data
print('==> Preparing data..')
transform_train = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.RandomCrop(224, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
])

transform_test = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
])

DOMAIN = "insects"
#hierarchy_path = Path(EXTERNAL_GBIF) / DOMAIN / "occurrences/second_filtering/occurrences_filtered_EUROPE_crop_list_fao_short.csv"
hierarchy_path = Path(EXTERNAL_GBIF) / DOMAIN / "occurrences.csv"

train_image_dir_path = Path(EXTERNAL_GBIF) / DOMAIN / "images" / "train"
test_image_dir_path = Path(EXTERNAL_GBIF) / DOMAIN / "images" / "test"

train_data_path = Path(EXTERNAL_GBIF) / DOMAIN / "train_moved.csv"
test_data_path = Path(EXTERNAL_GBIF) / DOMAIN / "test_moved.csv"

# 
strategy_train = GBIFPreparationStrategy(image_dir_path=str(train_image_dir_path), hierarchy_path=str(hierarchy_path), prepared_data_path=str(train_data_path))
dataset_train = GBIF(strategy=strategy_train)

strategy_test = GBIFPreparationStrategy(image_dir_path=str(test_image_dir_path), hierarchy_path=str(hierarchy_path), prepared_data_path=str(test_data_path))
dataset_test= GBIF(strategy=strategy_test)

# TODO: lav mappings/counts om sådan at vi tæller for hele datasættet?
mappings = dataset_train.strategy.get_label_mappings()
class_counts_dict = dataset_train.strategy.get_class_counts()

h_train_dataset = HierarchicalTrainingDataset(
    dataset_train,
    mappings,
    transform=transform_train
)

h_test_dataset = HierarchicalTrainingDataset(
    dataset_test,
    mappings,
    transform=transform_test
)


trainloader = DataLoader(
    h_train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    drop_last=True
)

testloader = DataLoader(
    h_test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    drop_last=False
)


print('==> Building model..')

model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)

use_cuda = torch.cuda.is_available()
device = torch.device("cuda" if use_cuda else "cpu")

model = VanillaSingle(model, class_counts_dict)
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

trainer = VanillaSingleTrainer(model, optimizer, num_epochs=NUM_EPOCHS, checkpoint_dir="checkpoints")
history = trainer.fit(trainloader, testloader)
