import torch
from torchmetrics import Metric
import numpy as np
import re
import os

class WAP(Metric):
    def __init__(self):
        super().__init__()
        self.add_state("wap", default=torch.tensor(0.0), dist_reduce_fx="sum")
        #self.add_state("count", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.levels = ['order', 'family', 'genus', 'species']
        
    def update(self, targets, class_counts, accuracies):

        batch_size = targets['order'].size(0)

        for level in self.levels:
            self.wap += class_counts[level] / class_counts['sum'] * accuracies[level]
    
    def compute(self):
        return self.wap
        
    def reset(self):
        super().reset()
        self.wap = torch.tensor(0.0)