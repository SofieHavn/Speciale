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

from src.modeling.config import GBIF_DATA_DIR, EXTERNAL_GBIF
from src.modeling.data_processing.datasets import GBIF, HierarchicalTrainingDataset, HierarchicalTrainingDataset
from src.modeling.data_processing.preparation import GBIFPreparationStrategy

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
image_dir_path = Path(GBIF_DATA_DIR) / DOMAIN / "images"
hierarchy_path = Path(EXTERNAL_GBIF) / DOMAIN / "occurrences/second_filtering/occurrences_filtered_EUROPE_crop_list_fao_short.csv"
prepared_data_path = Path(GBIF_DATA_DIR) / DOMAIN / "prepared_data.csv"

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

class model_bn(nn.Module):
    def __init__(self, model, feature_size=512,classes_num=100):

        super(model_bn, self).__init__() 

        self.features_2 =  nn.Sequential(*list(model.children())[:-2])

        self.max = nn.MaxPool2d(kernel_size=7, stride=7)

        self.num_ftrs = 2048 * 1 * 1
        self.features_1 = nn.Sequential(
           nn.BatchNorm1d(self.num_ftrs),
           #nn.Dropout(0.5),
           nn.Linear(self.num_ftrs, feature_size),
           nn.BatchNorm1d(feature_size),
           nn.ELU(inplace=True),
           #nn.Dropout(0.5),
           #nn.Linear(feature_size, classes_num),
        )

  
    #TODO andet argumetn i linnear er hvor mange labels der er på det niveau (måske?)
        self.order_classifier = nn.Sequential(
            nn.Linear(feature_size , 6),
            nn.Softmax(1)
        )

        self.family_classifier = nn.Sequential(
            nn.Linear(feature_size, 14),
            nn.Softmax(1)
        )

        self.genus_classifier = nn.Sequential(
            nn.Linear(feature_size, 99),
            nn.Softmax(1)
        )
        self.species_classifier = nn.Sequential(
                    nn.Linear(feature_size , 132),
                    nn.Softmax(1)
            )
    
     
    #def forward(self, x, targets):
    def forward(
        self,
        x,
        species_targets,
        genus_targets,
        family_targets,
        order_targets,
    ):


        x = self.features_2(x)   
        x = self.max(x)

        x = x.view(x.size(0), -1)

        x = self.features_1(x) # N * 512

        # TODO: changed
        # Feature splitting into three parts for hierarchical classification
        # x_1 =  x[:,  0:200]
        # x_2 =  x[:,200:400]
        # x_3 =  x[:,400:600]

        # order_input  = torch.cat([x_1, x_2.detach(),x_3.detach()],1)
        # family_input = torch.cat([     x_2,x_3.detach()],1)
        # species_input = x_3

        order_input = x
        family_input = x
        genus_input = x
        species_input = x

        
#---------------------------------------------------------------------------------------
        #order_targets, family_targets= get_order_family_target(targets)


#---------------------------------------------------------------------------------------
        order_out = self.order_classifier(order_input)
        ce_loss_order = criterion_NLLLoss(torch.log(order_out), order_targets) 

#---------------------------------------------------------------------------------------
        family_out = self.family_classifier(family_input)
        ce_loss_family = criterion_NLLLoss(torch.log(family_out), family_targets) 

#---------------------------------------------------------------------------------------
        genus_out = self.genus_classifier(genus_input)
        ce_loss_genus = criterion_NLLLoss(torch.log(genus_out), genus_targets) 

#---------------------------------------------------------------------------------------
 
        species_out = self.species_classifier(species_input)
        ce_loss_species = criterion_NLLLoss(torch.log(species_out), species_targets)

#---------------------------------------------------------------------------------------
        ce_loss =  ce_loss_order + ce_loss_family + ce_loss_genus + ce_loss_species 

        return ce_loss, [species_out,species_targets], [genus_out, genus_targets],\
                        [family_out, family_targets],\
                        [order_out, order_targets]

use_cuda = torch.cuda.is_available()
device = torch.device("cuda" if use_cuda else "cpu")

net = model_bn(net, Hiden_Number, 100)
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

def test(epoch,net,testloader,optimizer):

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
            test_order_acc, test_family_acc,test_genus_acc,test_species_acc = test(epoch, net,testloader,optimizer)
            if test_species_acc >max_val_acc:
                max_val_acc = test_species_acc
            print("max_val_acc ==", max_val_acc)

    except Exception as exception:
        logger.exception(exception)
        raise

