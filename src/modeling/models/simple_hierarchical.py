import torch
import torch.nn as nn

## heavily inspired by 
## https://github.com/PRIS-CV/Fine-Grained-or-Not/blob/main/birds/Birds_ours_resnet.py
class SimpleHierarchical(nn.Module):
    def __init__(self, model, class_count_dict, feature_size=512):
        super(SimpleHierarchical, self).__init__()

        assert feature_size % 4 == 0, "feature_size must be divisible by 4"

        self.features = nn.Sequential(*list(model.children())[:-2])
        self.pool = nn.MaxPool2d(kernel_size=7, stride=7)

        self.num_ftrs = model.fc.in_features

        self.feature_projection = nn.Sequential(
            nn.BatchNorm1d(self.num_ftrs),
            nn.Linear(self.num_ftrs, feature_size),
            nn.BatchNorm1d(feature_size),
            nn.ELU(inplace=True),
        )

        chunk_size = feature_size // 4

        self.order_classifier = nn.Linear(
            feature_size, class_count_dict["order"]
        )
        self.family_classifier = nn.Linear(
            chunk_size * 3, class_count_dict["family"]
        )
        self.genus_classifier = nn.Linear(
            chunk_size * 2, class_count_dict["genus"]
        )
        self.species_classifier = nn.Linear(
            chunk_size, class_count_dict["species"]
        )

        self.class_count_dict = class_count_dict

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        x = x.flatten(1)

        x = self.feature_projection(x)

        # Split features into four groups
        x_1, x_2, x_3, x_4 = torch.chunk(x, 4, dim=1)

        # Hierarchical feature sharing with gradient detachment
        order_input = torch.cat(
            [x_1, x_2.detach(), x_3.detach(), x_4.detach()],
            dim=1,
        )

        family_input = torch.cat(
            [x_2, x_3.detach(), x_4.detach()],
            dim=1,
        )

        genus_input = torch.cat(
            [x_3, x_4.detach()],
            dim=1,
        )

        species_input = x_4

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