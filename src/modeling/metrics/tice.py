import torch
from torchmetrics import Metric
import numpy as np
import re
import os

class TICE(Metric):
    def __init__(self):
        super().__init__()
        self.add_state("total_tice", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("count", default=torch.tensor(0.0), dist_reduce_fx="sum")
        
    def update(self, preds, targets):
        
        
        # Accumulate state
        self.total_fpa += sum(batch_data["total_tice"])
        self.count += len(batch_data["total_tice"])


    def compute(self):
        return {
            "avg_tice": self.total_tice / self.count,
        }

    def reset(self):
        super().reset()
        self.total_fpa = torch.tensor(0.0)
        self.count = torch.tensor(0.0)