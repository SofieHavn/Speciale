import torch
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix


class ModelAnalyzer:
    def __init__(self):
        self.levels = ["order", "family", "genus", "species"]
        self.reset()

    def reset(self):
        self.predictions = {level: [] for level in self.levels}
        self.targets = {level: [] for level in self.levels}

    @torch.no_grad()
    def update(self, preds, targets):
        for level in self.levels:
            predicted = preds[level].argmax(dim=1)

            self.predictions[level].append(
                predicted.detach().cpu()
            )
            self.targets[level].append(
                targets[level].detach().cpu()
            )

    def analyze_classes(self, level):
        y_true = torch.cat(self.targets[level]).numpy()
        y_pred = torch.cat(self.predictions[level]).numpy()

        precision, recall, f1, support = (
            precision_recall_fscore_support(
                y_true,
                y_pred,
                zero_division=0
            )
        )

        class_ids = sorted(set(y_true) | set(y_pred))

        return pd.DataFrame({
            "class_id": class_ids,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support
        })
    def analyze_confusion(self, level):
        y_true = torch.cat(self.targets[level]).numpy()
        y_pred = torch.cat(self.predictions[level]).numpy()

        class_ids = sorted(set(y_true) | set(y_pred))

        cm = confusion_matrix(
            y_true,
            y_pred,
            labels=class_ids
        )

        return pd.DataFrame(
            cm,
            index=class_ids,
            columns=class_ids
        )

    def compute(self):
        return {
            "classes": {
                level: self.analyze_classes(level)
                for level in self.levels
            },
            "confusion": {
                level: self.analyze_confusion(level)
                for level in self.levels
            }
        }