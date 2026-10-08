import torch
import torch.nn as nn

criterion = nn.CrossEntropyLoss()
criterion_NLLLoss = nn.NLLLoss()

class VanillaSingle(nn.Module):
    def __init__(self, model, class_count_dict, feature_size=512):

        super(VanillaSingle, self).__init__() 

        self.features =  nn.Sequential(*list(model.children())[:-2])
        self.pool = nn.MaxPool2d(kernel_size=7, stride=7)

        self.num_ftrs = 2048 * 1 * 1
        self.model = nn.Sequential(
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
            nn.Linear(feature_size, class_count_dict['order'])
        )

        self.family_classifier = nn.Sequential(
            nn.Linear(feature_size, class_count_dict['family']),
        )

        self.genus_classifier = nn.Sequential(
            nn.Linear(feature_size, class_count_dict['genus']),
        )
        self.species_classifier = nn.Sequential(
                    nn.Linear(feature_size, class_count_dict['species'])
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


        x = self.features(x)   
        x = self.pool(x)

        # NOTE: changed
        #x = x.view(x.size(0), -1)
        x = x.flatten(1)

        x = self.model(x) # N * 512

        # NOTE: changed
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

        order_out = self.order_classifier(order_input)
        family_out = self.family_classifier(family_input)
        genus_out = self.genus_classifier(genus_input)
        species_out = self.species_classifier(species_input)

        return {
            "order": order_out,
            "family": family_out,
            "genus": genus_out,
            "species": species_out,
        }
# #---------------------------------------------------------------------------------------
#         #order_targets, family_targets= get_order_family_target(targets)


# #---------------------------------------------------------------------------------------
#         order_out = self.order_classifier(order_input)
#         ce_loss_order = criterion_NLLLoss(torch.log(order_out), order_targets) 

# #---------------------------------------------------------------------------------------
#         family_out = self.family_classifier(family_input)
#         ce_loss_family = criterion_NLLLoss(torch.log(family_out), family_targets) 

# #---------------------------------------------------------------------------------------
#         genus_out = self.genus_classifier(genus_input)
#         ce_loss_genus = criterion_NLLLoss(torch.log(genus_out), genus_targets) 

# #---------------------------------------------------------------------------------------
 
#         species_out = self.species_classifier(species_input)
#         ce_loss_species = criterion_NLLLoss(torch.log(species_out), species_targets)

# #---------------------------------------------------------------------------------------
#         ce_loss =  ce_loss_order + ce_loss_family + ce_loss_genus + ce_loss_species 

#         return ce_loss, [species_out,species_targets], [genus_out, genus_targets],\
#                         [family_out, family_targets],\
#                         [order_out, order_targets]
