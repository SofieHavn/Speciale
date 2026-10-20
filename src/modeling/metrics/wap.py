import torch
from torchmetrics import Metric
import numpy as np
import re
import os

class WAP(Metric):
    def __init__(self):
        super().__init__()
        self.add_state("total_fpa", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("count", default=torch.tensor(0.0), dist_reduce_fx="sum")
        
    def update(self, preds, targets):
        
        
        # Accumulate state
        self.total_fpa += sum(batch_data["fpa_score"])
        self.count += len(batch_data["fpa_score"])


    def compute(self):
        return {
            "avg_fpa": self.total_fpa / self.count,
        }

    def reset(self):
        super().reset()
        self.total_fpa = torch.tensor(0.0)
        self.count = torch.tensor(0.0)