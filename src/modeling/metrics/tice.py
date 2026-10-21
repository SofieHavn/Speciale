import torch
from torchmetrics import Metric
import numpy as np
import re
import os

class TICE(Metric):
    def __init__(self):
        super().__init__()
        # total tice is the number of paths with CONSISTENT prediction paths 
        self.add_state("total_tice", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("count", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.levels = ['order', 'family', 'genus', 'species']
        
    def update(self, preds, targets):

        batch_size = targets['order'].size(0)
        
        # construct list of each pred [order, family, genus, species]

        # check if the list is in the tree of consistent prediction paths

    def compute(self):
        # TICE is defined as an INconsistency measure so we subtract the measure
        # from the total count
        return (self.count - self.total_tice) / self.count
        
    def reset(self):
        super().reset()
        self.total_tice = torch.tensor(0.0)
        self.count = torch.tensor(0.0)