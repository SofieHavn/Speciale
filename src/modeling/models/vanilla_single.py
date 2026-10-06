import os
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

criterion = nn.CrossEntropyLoss()
criterion_NLLLoss = nn.NLLLoss()

class vanilla_single(nn.Module):
    def __init__(self, model, feature_size=512, classes_num=100):

        super(vanilla_single, self).__init__() 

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
