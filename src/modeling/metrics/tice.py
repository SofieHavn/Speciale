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
        
    def update(self, preds, targets, prediction_tree_tensor):

        batch_size = targets['order'].size(0)
        #prediction_tree_tensor has shape (num_paths, 4) 
        
        # construct list of each pred [order, family, genus, species]
        pred_list = []
        for level in self.levels:
            p = preds[level]
            if p.ndim > 1:
                p = p.argmax(dim=-1)
            pred_list.append(p)

        # (batch_size, 4)
        pred_tensor = torch.stack(pred_list, dim=1)

        # broadcasting to compare (batch_size, 1, 4) with (1, num_tree_paths, 4)
        # boolean matrix of shape (batch_size, num_tree_paths, 4)
        matches = pred_tensor.unsqueeze(1) == prediction_tree_tensor.unsqueeze(0)
        
        # Check if all 4 levels match (dim 2), then check if ANY path matched (dim 1)
        is_consistent = matches.all(dim=2).any(dim=1)
        self.total_tice += is_consistent.sum()
        self.count += batch_size

    def compute(self):
        # TICE is defined as an INconsistency measure so we subtract the measure
        # from the total count
        return (self.count - self.total_tice) / self.count
        
    def reset(self):
        super().reset()
        self.total_tice = torch.tensor(0.0)
        self.count = torch.tensor(0.0)
