from pathlib import Path
import torch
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


use_cuda = torch.cuda.is_available()
device = torch.device("cuda" if use_cuda else "cpu")


def train(epoch,net,trainloader,optimizer):
    print('\nEpoch: %d' % epoch)
    net.train()
    train_loss = 0

    order_correct = 0
    family_correct = 0
    genus_correct = 0
    species_correct = 0


    order_total = 0
    family_total= 0
    genus_total= 0
    species_total= 0

    idx = 0
    

    #for batch_idx, (inputs, targets) in enumerate(trainloader):
    for batch_idx, (inputs, targets) in enumerate(trainloader):

        
        order_targets = targets["order"]
        family_targets = targets["family"]
        genus_targets = targets["genus"]
        species_targets = targets["species"]

        inputs = inputs.to(device)
        species_targets = species_targets.to(device)
        genus_targets = genus_targets.to(device)
        family_targets = family_targets.to(device)
        order_targets = order_targets.to(device)

        idx = batch_idx

        optimizer.zero_grad()
        #inputs, targets = Variable(inputs), Variable(targets)
        #out, ce_loss = net(inputs, targets)

        # ce_loss,\
        # [species_out, species_targets],\
        # [family_out, family_targets],\
        # [order_out, order_targets] = net(inputs, targets)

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


        loss = ce_loss

        loss.backward()
        optimizer.step()

        train_loss += loss.item()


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


    train_order_acc = 100.*order_correct/order_total
    train_family_acc = 100.*family_correct/family_total
    train_genus_acc = 100.*genus_correct/genus_total
    train_species_acc = 100.*species_correct/species_total

    train_loss = train_loss/(idx+1) 
    print('Iteration %d, train_order_acc = %.5f,train_family_acc = %.5f,\
train_genus_acc = %.5f, train_species_acc = %.5f, train_loss = %.6f' % \
                          (epoch, train_order_acc,train_family_acc,train_genus_acc,train_species_acc,train_loss))
    return train_order_acc, train_family_acc,train_genus_acc,train_species_acc,train_loss