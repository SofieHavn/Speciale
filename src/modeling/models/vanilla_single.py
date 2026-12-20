import torch
import torch.nn as nn

## heavily inspired by
## https://github.com/PRIS-CV/Fine-Grained-or-Not/blob/main/birds/Birds_ours_resnet.py
class VanillaSingle(nn.Module):
    def __init__(self, model, class_count_dict, feature_size=512):

        super(VanillaSingle, self).__init__() 

        self.features =  nn.Sequential(*list(model.children())[:-2])
        self.pool = nn.MaxPool2d(kernel_size=7, stride=7)

        #self.num_ftrs = 2048 * 1 * 1
        self.num_ftrs = model.fc.in_features

        self.feature_projection = nn.Sequential(
           nn.BatchNorm1d(self.num_ftrs),
           nn.Linear(self.num_ftrs, feature_size),
           nn.BatchNorm1d(feature_size),
           nn.ELU(inplace=True),
        )
  
        self.order_classifier = nn.Linear(feature_size, class_count_dict['order'])
        self.family_classifier = nn.Linear(feature_size, class_count_dict['family'])
        self.genus_classifier = nn.Linear(feature_size, class_count_dict['genus'])
        self.species_classifier = nn.Linear(feature_size, class_count_dict['species'])
        
        self.class_count_dict = class_count_dict
     
    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)

        x = x.flatten(1)

        x = self.feature_projection(x) # N * 512

        order_out = self.order_classifier(x)
        family_out = self.family_classifier(x)
        genus_out = self.genus_classifier(x)
        species_out = self.species_classifier(x)

        return {
            "order": order_out,
            "family": family_out,
            "genus": genus_out,
            "species": species_out,
        }
