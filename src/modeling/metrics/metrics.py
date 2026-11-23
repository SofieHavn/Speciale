import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[3]))
import torch
from torchmetrics import Metric, Accuracy, F1Score
from torchmetrics import MetricCollection
from torchmetrics.classification import MulticlassCalibrationError
from torchmetrics import MeanMetric
from modeling.metrics.fpa import FPA
from modeling.metrics.tice import TICE
import numpy as np
import torch.nn.functional as F

class HierarchicalMetricSuite:
    def __init__(self, device, class_counts, prediction_tree_tensor):
        metrics = MetricCollection({
            'loss': MeanMetric(),
            'species_macro_f1': F1Score(task="multiclass", num_classes=class_counts['species'], average='macro'),
            'genus_macro_f1': F1Score(task="multiclass", num_classes=class_counts['genus'], average='macro'),
            'family_macro_f1': F1Score(task="multiclass", num_classes=class_counts['family'], average='macro'),
            'order_macro_f1': F1Score(task="multiclass", num_classes=class_counts['order'], average='macro'),
            'species_acc': Accuracy(task="multiclass", num_classes=class_counts['species']),
            'genus_acc': Accuracy(task="multiclass", num_classes=class_counts['genus']),
            'family_acc': Accuracy(task="multiclass", num_classes=class_counts['family']),
            'order_acc': Accuracy(task="multiclass", num_classes=class_counts['order']),
            'fpa': FPA(), #FullPathAccuracy
            'tice': TICE(), #TreebasedInconsistencyErrorRate

            'species_top5_acc': Accuracy(task="multiclass", num_classes=class_counts['species'], top_k=5),
            'genus_top5_acc': Accuracy(task="multiclass", num_classes=class_counts['genus'], top_k=5),
            'species_macro_acc': Accuracy(task="multiclass", num_classes=class_counts['species'], average='macro'),
            'genus_macro_acc': Accuracy(task="multiclass", num_classes=class_counts['genus'], average='macro'),
            'family_macro_acc': Accuracy(task="multiclass", num_classes=class_counts['family'], average='macro'),
            'order_macro_acc': Accuracy(task="multiclass", num_classes=class_counts['order'], average='macro'),
            'species_ece': MulticlassCalibrationError(num_classes=class_counts['species'], n_bins=15, norm='l1'),
            'genus_ece': MulticlassCalibrationError(num_classes=class_counts['genus'], n_bins=15, norm='l1'),

        })
        self.collection = metrics.to(device)
        self.prediction_tree_tensor = prediction_tree_tensor
        self.class_counts = class_counts
        self.class_counts['sum'] = class_counts['order'] + class_counts['family'] + class_counts['genus'] + class_counts['species']
        self.levels = ['order', 'family', 'genus', 'species']
        self.device = device

    def update(self, preds, targets, batch_loss):
        """
        preds: Model distance matrix output (Batch, M, M)
        
        """
        batch_size = targets['order'].size(0)
        self.collection['species_acc'].update(preds['species'], targets['species'])
        self.collection['genus_acc'].update(preds['genus'], targets['genus'])
        self.collection['family_acc'].update(preds['family'], targets['family'])
        self.collection['order_acc'].update(preds['order'], targets['order'])

        self.collection['species_macro_f1'].update(preds['species'], targets['species'])
        self.collection['genus_macro_f1'].update(preds['genus'], targets['genus'])
        self.collection['family_macro_f1'].update(preds['family'], targets['family'])
        self.collection['order_macro_f1'].update(preds['order'], targets['order'])

        self.collection['loss'].update(batch_loss, weight=batch_size)
        self.collection['fpa'].update(preds, targets, self.device)
        self.collection['tice'].update(preds, targets, self.prediction_tree_tensor, self.device)

        self.collection['species_top5_acc'].update(preds['species'], targets['species'])
        self.collection['genus_top5_acc'].update(preds['genus'], targets['genus'])
        self.collection['species_ece'].update(preds['species'], targets['species'])
        self.collection['genus_ece'].update(preds['genus'], targets['genus'])
        
        self.collection['species_macro_acc'].update(preds['species'], targets['species'])
        self.collection['genus_macro_acc'].update(preds['genus'], targets['genus'])
        self.collection['family_macro_acc'].update(preds['family'], targets['family'])
        self.collection['order_macro_acc'].update(preds['order'], targets['order'])

        #print(preds)
        # print(preds['order'].argmax(dim=1)[0].item())
        # print(preds['family'].argmax(dim=1)[0].item())
        # print(preds['genus'].argmax(dim=1)[0].item())
        # print(preds['species'].argmax(dim=1)[0].item())

    def compute(self):
        results = self.collection.compute()
        hier_macro_f1 = 0.0
        hier_macro_f1_custom = 0.0

        self.hier_weights = {
            'order': 0.1,
            'family': 0.15,
            'genus': 0.25,
            'species': 0.5
        }
        
        # Calculate wAP using the final computed accuracies (weighted average precision)
        wap = 0.0
        for level in self.levels:
            acc_key = f"{level}_acc"
            # class_num_l / sum(class_num_k) * P_l
            weight = self.class_counts[level] / self.class_counts['sum']
            wap += weight * results[acc_key]

            # hierarchical macro f1 with custom weights
            hier_macro_f1_custom += self.hier_weights[level] * results[f'{level}_macro_f1']
            hier_macro_f1 += weight * results[f'{level}_macro_f1']

        results['wap'] = wap
        results['hier_macro_f1'] = hier_macro_f1
        results['hier_macro_f1_custom'] = hier_macro_f1_custom
        return results

    def reset(self):
        self.collection.reset()
    