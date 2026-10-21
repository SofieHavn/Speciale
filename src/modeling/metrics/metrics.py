import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[3]))
import torch
from torchmetrics import Metric, Accuracy
from torchmetrics import MetricCollection
from torchmetrics import MeanMetric
from modeling.metrics.fpa import FPA
from modeling.metrics.tice import TICE
from modeling.metrics.wap import WAP
import numpy as np
import torch.nn.functional as F

class HierarchicalMetricSuite:
    def __init__(self, device, class_counts):
        metrics = MetricCollection({
            'loss': MeanMetric(),
            'species_acc': Accuracy(task="multiclass", num_classes=class_counts['species']),
            'genus_acc': Accuracy(task="multiclass", num_classes=class_counts['genus']),
            'family_acc': Accuracy(task="multiclass", num_classes=class_counts['family']),
            'order_acc': Accuracy(task="multiclass", num_classes=class_counts['order']),
            'fpa': FPA(), #FullPathAccuracy
            'tice': TICE(), #TreebasedInconsistencyErrorRate
            'wAP': WAP() #weighted average precision
        })
        self.collection = metrics.to(device)

    def update(self, preds, targets, batch_loss):
        """
        preds: Model distance matrix output (Batch, M, M)
        
        """
        self.collection['species_acc'].update(preds['species'], targets['species'])
        self.collection['genus_acc'].update(preds['genus'], targets['genus'])
        self.collection['family_acc'].update(preds['family'], targets['family'])
        self.collection['order_acc'].update(preds['order'], targets['order'])
        self.collection['loss'].update(batch_loss)
        self.collection['fpa'].update(preds, targets)

        #print(preds)
        print(preds['species'].argmax(dim=1))

    def compute(self):
        return self.collection.compute()

    def reset(self):
        self.collection.reset()
    