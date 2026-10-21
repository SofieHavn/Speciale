import torch
from torchmetrics import Metric
import numpy as np
import re
import os

class FPA(Metric):
    def __init__(self):
        super().__init__()
        self.add_state("total_fpa", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("count", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.levels = ['order', 'family', 'genus', 'species']
        
    def update(self, preds, targets):

        batch_size = targets['order'].size(0)
        
        # assume all items in the batch have a correct full path
        is_full_path_correct = torch.ones(batch_size, dtype=torch.bool, device=targets['order'].device)
        
        for level in self.levels:
            # check correctness for this specific level
            level_correct = preds[level].argmax(dim=1) == targets[level]
            
            # if wrong at ANY level, it becomes False
            is_full_path_correct = is_full_path_correct & level_correct

        # Add the number of fully correct paths in this batch
        self.total_fpa += is_full_path_correct.sum()
        self.count += batch_size

    def compute(self):
        return self.total_fpa / self.count
        
    def reset(self):
        super().reset()
        self.total_fpa = torch.tensor(0.0)
        self.count = torch.tensor(0.0)