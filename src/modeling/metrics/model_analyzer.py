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
            "misclassifications": {
                level: self.analyze_misclassifications(level)
                for level in self.levels
            },
            "correct_examples": {
                level: self.analyze_correct_examples(level)
                for level in self.levels
            },

        }

    def save(self, results, mappings, output_dir, dataset_key):         
        for level, df in results["analysis"]["classes"].items():
    
            id_to_name = {idx: name for name, idx in mappings[level].items()}
            df["class_name"] = df["class_id"].map(id_to_name)
            df.to_csv(
                output_dir / f"{dataset_key}_{level}_performance.csv",
                index=False
            )
    
            hard_classes = (
                df[df["support"] > 0]
                .sort_values("f1")
                .head(20)
            )
    
            hard_classes.to_csv(
                output_dir / f"{dataset_key}_{level}_hard_classes.csv",
                index=False
            )
    
            print(f"\n{level.upper()} - Hardest classes")
            print(hard_classes.to_string(index=False))
    
    
        for level in mappings:
            id_to_name = {
                idx: name for name, idx in mappings[level].items()
            }
            mistakes = results["analysis"]["misclassifications"][level].copy()
            correct_examples = results["analysis"]["correct_examples"][level].copy()
    
            mistakes[f"true_{level}"] = mistakes["true_class_id"].map(id_to_name)
            mistakes[f"predicted_{level}"] = mistakes["predicted_class_id"].map(id_to_name)
            correct_examples[f"true_{level}"] = correct_examples["true_class_id"].map(id_to_name)
    
            mistakes.to_csv(
                output_dir / f"{dataset_key}_{level}_misclassifications.csv",
                index=False
            )
            correct_examples.to_csv(
                output_dir / f"{dataset_key}_{level}_correct_examples.csv",
                index=False
            )
        
        print(f"\nAnalysis for {dataset_key} saved to: {output_dir}")