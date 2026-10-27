import torch
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix


class ModelAnalyzer:
    def __init__(self):
        self.levels = ["order", "family", "genus", "species"]
        self.reset()

    def reset(self):
        self.image_paths = []
        self.predictions = {level: [] for level in self.levels}
        self.targets = {level: [] for level in self.levels}

    @torch.no_grad()
    def update(self, preds, targets, image_paths):
        self.image_paths.extend(image_paths)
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
    def analyze_misclassifications(self, level="species"):
        y_true = torch.cat(self.targets[level]).numpy()
        y_pred = torch.cat(self.predictions[level]).numpy()

        return pd.DataFrame({
            "dataset_index": range(len(y_true)),
            "image_path": self.image_paths,
            "true_class_id": y_true,
            "predicted_class_id": y_pred
        }).query("true_class_id != predicted_class_id")

    def analyze_correct_examples(self, level="species"):
        y_true = torch.cat(self.targets[level]).numpy()
        y_pred = torch.cat(self.predictions[level]).numpy()

        return pd.DataFrame({
            "dataset_index": range(len(y_true)),
            "image_path": self.image_paths,
            "true_class_id": y_true,
        }).loc[y_true == y_pred]

    def compute(self):
        return {
            "classes": {
                level: self.analyze_classes(level)
                for level in self.levels
            },
            "confusion": {
                level: self.analyze_confusion(level)
                for level in self.levels
            },
            "misclassifications": self.analyze_misclassifications("species"),
            "correct_examples": self.analyze_correct_examples("species"),

        }