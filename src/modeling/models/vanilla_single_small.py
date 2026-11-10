import torch
import torch.nn as nn

class VanillaSingleSmall(nn.Module):
    def __init__(self, model, class_count_dict, feature_size=512):

        super(VanillaSingleSmall, self).__init__() 

        # overwrite first two layers for smaller image resolution
        model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        model.maxpool = nn.Identity()

        self.features =  nn.Sequential(*list(model.children())[:-2])
        self.pool = nn.MaxPool2d(kernel_size=7, stride=7)
        
        #self.num_ftrs = 2048 * 1 * 1
        self.num_ftrs = model.fc.in_features

        self.feature_projection = nn.Sequential(
           nn.BatchNorm1d(self.num_ftrs),
           #nn.Dropout(0.5),
           nn.Linear(self.num_ftrs, feature_size),
           nn.BatchNorm1d(feature_size),
           nn.ELU(inplace=True),
           #nn.Dropout(0.5),
           #nn.Linear(feature_size, classes_num),
        )
  
        self.order_classifier = nn.Linear(feature_size, class_count_dict['order'])
        self.family_classifier = nn.Linear(feature_size, class_count_dict['family'])
        self.genus_classifier = nn.Linear(feature_size, class_count_dict['genus'])
        self.species_classifier = nn.Linear(feature_size, class_count_dict['species'])
        
        self.class_count_dict = class_count_dict
     
    #def forward(self, x, targets):
    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)

        # NOTE: changed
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
