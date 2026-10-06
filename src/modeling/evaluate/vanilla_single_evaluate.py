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

from config import GBIF_DATA_DIR, EXTERNAL_GBIF
from modeling.data_processing.datasets import GBIF, HierarchicalTrainingDataset, HierarchicalTrainingDataset
from modeling.data_processing.preparation import GBIFPreparationStrategy

use_cuda = torch.cuda.is_available()
device = torch.device("cuda" if use_cuda else "cpu")

def evaluate(epoch,net,testloader,optimizer):

    net.eval()
    test_loss = 0


    order_correct = 0
    family_correct = 0
    genus_correct = 0
    species_correct = 0


    order_total = 0
    family_total= 0
    genus_total= 0
    species_total= 0


    idx = 0
    #for batch_idx, (inputs, targets) in enumerate(testloader):
    for batch_idx, (inputs, targets) in enumerate(testloader):
        idx = batch_idx
        with torch.no_grad():

            
            order_targets = targets["order"]
            family_targets = targets["family"]
            genus_targets = targets["genus"]
            species_targets = targets["species"]


            inputs = inputs.to(device)
            species_targets = species_targets.to(device)
            genus_targets = genus_targets.to(device)
            family_targets = family_targets.to(device)
            order_targets = order_targets.to(device)

        # with torch.no_grad():
        #     idx = batch_idx
        #     if use_cuda:
        #         inputs, targets = inputs.cuda(), targets.cuda()
        #     inputs, targets = Variable(inputs), Variable(targets)
            #out, ce_loss = net(inputs,targets)

            ce_loss, \
                    [species_out, species_targets], \
                    [genus_out, genus_targets], \
                    [family_out, family_targets], \
                    [order_out, order_targets] = net(
                        inputs,
                        species_targets,
                        genus_targets,
                        family_targets,
                        order_targets,
                    )

            test_loss += ce_loss.item()

            _, order_predicted = torch.max(order_out.data, 1)
            order_total += order_targets.size(0)
            order_correct += order_predicted.eq(order_targets.data).cpu().sum().item()

            _, family_predicted = torch.max(family_out.data, 1)
            family_total += family_targets.size(0)
            family_correct += family_predicted.eq(family_targets.data).cpu().sum().item()

            _, genus_predicted = torch.max(genus_out.data, 1)
            genus_total += genus_targets.size(0)
            genus_correct += genus_predicted.eq(genus_targets.data).cpu().sum().item()


            _, species_predicted = torch.max(species_out.data, 1)
            species_total += species_targets.size(0)
            species_correct += species_predicted.eq(species_targets.data).cpu().sum().item()

            




    test_order_acc = 100.*order_correct/order_total
    test_family_acc = 100.*family_correct/family_total
    test_genus_acc = 100.*genus_correct/genus_total
    test_species_acc = 100.*species_correct/species_total

    test_loss = test_loss/(idx+1)
    print('Iteration %d,  test_order_acc = %.5f,test_family_acc = %.5f,\
test_genus_acc = %.5f, test_species_acc = %.5f, test_loss = %.6f' % \
                          (epoch, test_order_acc,test_family_acc,test_genus_acc,test_species_acc,test_loss))
    return test_order_acc, test_family_acc,test_genus_acc,test_species_acc
