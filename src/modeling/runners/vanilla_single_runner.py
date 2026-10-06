# https://github.com/PRIS-CV/Fine-Grained-or-Not/blob/main/air/Airs_ours_resnet.py
from __future__ import print_function
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[3]))


import os
# import nni
from pathlib import Path
import time
import torch
import logging
import argparse
import torchvision
import random
import torch.nn as nn
import numpy as np
import torch.optim as optim
import torch.nn.functional as F
from torch.autograd import Variable
import torch.backends.cudnn as cudnn
import torchvision
import torchvision.transforms as transforms
import torchvision.models as models
from torch.utils.data import DataLoader
import torch.utils.data
from train.vanilla_single_train import train    
from evaluate.vanilla_single_evaluate import evaluate

from config import GBIF_DATA_DIR, EXTERNAL_GBIF
from modeling.data_processing.datasets import GBIF, HierarchicalTrainingDataset, HierarchicalTrainingDataset
from modeling.data_processing.preparation import GBIFPreparationStrategy
from models.vanilla_single import vanilla_single

logger = logging.getLogger('fine-grained-or-not')

#os.environ["CUDA_VISIBLE_DEVICES"] = "5"

BATCH_SIZE = 64
Hiden_Number = 600
lr = 0.1
nb_epoch = 1
criterion = nn.CrossEntropyLoss()

criterion_NLLLoss = nn.NLLLoss()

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
image_dir_path = Path(EXTERNAL_GBIF) / DOMAIN / "images"
hierarchy_path = Path(EXTERNAL_GBIF) / DOMAIN / "occurrences/second_filtering/occurrences_filtered_EUROPE_crop_list_fao_short.csv"
prepared_data_path = Path(EXTERNAL_GBIF) / DOMAIN / "prepared_data.csv"

strategy = GBIFPreparationStrategy(image_dir_path=str(image_dir_path), hierarchy_path=str(hierarchy_path), prepared_data_path=str(prepared_data_path))
dataset = GBIF(strategy=strategy)

train_size = int(0.8 * len(dataset))
test_size = len(dataset) - train_size

train_dataset, test_dataset = torch.utils.data.random_split(
    dataset,
    [train_size, test_size],
    generator=torch.Generator().manual_seed(42)
)

mappings = dataset.strategy.get_label_mappings()
print("Mappings:")
for level, mapping in mappings.items():
    print(level, len(mapping))

h_train_dataset = HierarchicalTrainingDataset(
    train_dataset,
    mappings,
    transform=transform_train
)

h_test_dataset = HierarchicalTrainingDataset(
    test_dataset,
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

#testset = torchvision.datasets.ImageFolder(root='/data/Aircraft/test', transform=transform_test)
#testloader = data.DataLoader(testset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, drop_last = True)


print('==> Building model..')

net = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)


use_cuda = torch.cuda.is_available()
device = torch.device("cuda" if use_cuda else "cpu")

net = vanilla_single(net, Hiden_Number, 100)
net = net.to(device)

if use_cuda:
    cudnn.benchmark = True
    # net.order_classifier.cuda()
    # net.family_classifier.cuda()
    # net.genus_classifier.cuda()
    # net.species_classifier.cuda()

    # net.features_1.cuda()
    # net.features_2.cuda()

    # net.order_classifier = torch.nn.DataParallel(net.order_classifier)
    # net.family_classifier = torch.nn.DataParallel(net.family_classifier)
    # net.genus_classifier = torch.nn.DataParallel(net.genus_classifier)
    # net.species_classifier = torch.nn.DataParallel(net.species_classifier)

    # net.features_1 = torch.nn.DataParallel(net.features_1)
    # net.features_2 = torch.nn.DataParallel(net.features_2)


def cosine_anneal_schedule(t):
    cos_inner = np.pi * (t % (nb_epoch  ))  # t - 1 is used when t has 1-based indexing.
    cos_inner /= (nb_epoch )
    cos_out = np.cos(cos_inner) + 1
    return float( 0.1 / 2 * cos_out)


optimizer = optim.SGD([
                        {'params': net.order_classifier.parameters(), 'lr': 0.1},
                        {'params': net.family_classifier.parameters(), 'lr': 0.1},
                        {'params': net.genus_classifier.parameters(), 'lr': 0.1},
                        {'params': net.species_classifier.parameters(), 'lr': 0.1},
                        {'params': net.features_1.parameters(),   'lr': 0.1},
                        {'params': net.features_2.parameters(),   'lr': 0.01},
    
                        
                     ], 
                      momentum=0.9, weight_decay=5e-4)



if __name__ == '__main__':
    try:
        max_val_acc = 0
        max_all_map_reverse = 0
        max_test_order_acc = 0
        max_test_family_acc = 0
        max_test_genus_acc = 0
        max_test_species_acc = 0
        for epoch in range(nb_epoch):

            optimizer.param_groups[0]['lr'] = cosine_anneal_schedule(epoch)
            optimizer.param_groups[1]['lr'] = cosine_anneal_schedule(epoch)
            optimizer.param_groups[2]['lr'] = cosine_anneal_schedule(epoch)
            optimizer.param_groups[3]['lr'] = cosine_anneal_schedule(epoch)
            optimizer.param_groups[4]['lr'] = cosine_anneal_schedule(epoch)
            optimizer.param_groups[5]['lr'] = cosine_anneal_schedule(epoch) / 10

            train(epoch, net,trainloader,optimizer)
            test_order_acc, test_family_acc,test_genus_acc,test_species_acc = evaluate(epoch, net,testloader,optimizer)
            if test_species_acc >max_val_acc:
                max_val_acc = test_species_acc
            print("max_val_acc ==", max_val_acc)

    except Exception as exception:
        logger.exception(exception)
        raise

