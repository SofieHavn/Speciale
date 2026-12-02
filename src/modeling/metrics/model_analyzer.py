import torch
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix
from torchmetrics import Accuracy
import numpy as np

class ModelAnalyzer:
    def __init__(self, class_counts, prediction_tree_tensor=None):
        self.levels = ["order", "family", "genus", "species"]
        self.reset()
        self.class_counts = class_counts
        self.prediction_tree_tensor = prediction_tree_tensor

    def reset(self):
        self.image_paths = []
        self.bboxes = []
        self.predictions = {level: [] for level in self.levels}
        self.targets = {level: [] for level in self.levels}
        self.confidences = {level: [] for level in self.levels}
        self.prediction_distribution_histograms = {}
        self.logit_distributions = {}

    def update_prediction_distribution_histograms(self, histograms):
        for key, counts in histograms.items():
            counts = np.asarray(counts, dtype=np.int64)
            if key in self.prediction_distribution_histograms:
                self.prediction_distribution_histograms[key] += counts
            else:
                self.prediction_distribution_histograms[key] = counts.copy()

    @torch.no_grad()
    def update(self, preds, targets, metadata):
        self.image_paths.extend(
            item["image_path"] for item in metadata
        )
        self.bboxes.extend(
            item["bbox"] for item in metadata
        )

        for level in self.levels:
            level_predictions = preds[level]
            predicted = level_predictions.argmax(dim=1)
            probability_sums = level_predictions.sum(dim=1)
            contains_negative_scores = torch.any(level_predictions < 0)
            is_probability_distribution = (
                not contains_negative_scores
                and torch.allclose(
                    probability_sums,
                    torch.ones_like(probability_sums),
                    atol=1e-4,
                    rtol=1e-4,
                )
            )
            probabilities = (
                level_predictions
                if is_probability_distribution
                else torch.softmax(level_predictions, dim=-1)
            )

            self.predictions[level].append(
                predicted.detach().cpu()
            )
            self.targets[level].append(
                targets[level].detach().cpu()
            )
            self.confidences[level].append(
                probabilities.max(dim=1).values.detach().cpu()
            )

    def analyze_classes(self, level):
        y_true_tensor = torch.cat(self.targets[level])
        y_pred_tensor = torch.cat(self.predictions[level])
        y_true = y_true_tensor.numpy()
        y_pred = y_pred_tensor.numpy()

        precision, recall, f1, support = (
            precision_recall_fscore_support(
                y_true,
                y_pred,
                zero_division=0
            )
        )

        class_ids = sorted(set(y_true) | set(y_pred))

        df_data = {
            "class_id": class_ids,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }

        accuracy_metric = Accuracy(
            task="multiclass",
            num_classes=self.class_counts[level],
            average=None
        )
        per_class_acc = accuracy_metric(y_pred_tensor, y_true_tensor).numpy()
        df_data[f"{level}_accuracy"] = per_class_acc[class_ids]

        # Compute hierarchical accuracies for all levels up to the current level
        current_idx = self.levels.index(level)
        hierarchical_levels = self.levels[:current_idx + 1]

        # Precompute correctness masks for all hierarchical levels
        correctness = {}
        for h_level in hierarchical_levels:
            h_true = torch.cat(self.targets[h_level])
            h_pred = torch.cat(self.predictions[h_level])
            correctness[h_level] = (h_pred == h_true).numpy()

        # For each class in class_ids, compute mean accuracy for each hierarchical level
        for h_level in hierarchical_levels:
            if h_level == level:
                continue  # Already computed via torchmetrics above
            
            h_accs = []
            corr_arr = correctness[h_level]
            for cid in class_ids:
                mask = (y_true == cid)
                if mask.sum() > 0:
                    h_accs.append(corr_arr[mask].mean())
                else:
                    h_accs.append(0.0)
            df_data[f"{h_level}_accuracy"] = h_accs

        # FPA
        is_full_path_correct = np.ones(len(y_true), dtype=bool)
        for h_level in hierarchical_levels:
            is_full_path_correct = is_full_path_correct & correctness[h_level]

        fpa_scores = []
        for cid in class_ids:
            mask = (y_true == cid)
            if mask.sum() > 0:
                fpa_scores.append(is_full_path_correct[mask].mean())
            else:
                fpa_scores.append(0.0)
        df_data["fpa"] = fpa_scores


        if self.prediction_tree_tensor is not None and level == "species":
            pred_list = [torch.cat(self.predictions[lvl]) for lvl in self.levels]
            pred_tensor = torch.stack(pred_list, dim=1) # (total_samples, 4)
            
            tree_tensor = self.prediction_tree_tensor.to(pred_tensor.device)
            matches = pred_tensor.unsqueeze(1) == tree_tensor.unsqueeze(0)
            is_consistent = matches.all(dim=2).any(dim=1)
            is_inconsistent = (~is_consistent).cpu().numpy()

            tice_scores = []
            for cid in class_ids:
                mask = (y_true == cid)
                if mask.sum() > 0:
                    tice_scores.append(is_inconsistent[mask].mean())
                else:
                    tice_scores.append(0.0)
            df_data["tice"] = tice_scores

        return pd.DataFrame(df_data)
    
    def analyze_misclassifications(self, level="species"):
        y_true = torch.cat(self.targets[level]).numpy()
        y_pred = torch.cat(self.predictions[level]).numpy()

        return pd.DataFrame({
            "dataset_index": range(len(y_true)),
            "image_path": self.image_paths,
            "bbox": self.bboxes,
            "true_class_id": y_true,
            "predicted_class_id": y_pred
        }).query("true_class_id != predicted_class_id")

    def analyze_correct_examples(self, level="species"):
        y_true = torch.cat(self.targets[level]).numpy()
        y_pred = torch.cat(self.predictions[level]).numpy()

        return pd.DataFrame({
            "dataset_index": range(len(y_true)),
            "image_path": self.image_paths,
            "bbox": self.bboxes,
            "true_class_id": y_true,
        }).loc[y_true == y_pred]

    def analyze_predictions(self, level):
        y_true = torch.cat(self.targets[level]).numpy()
        y_pred = torch.cat(self.predictions[level]).numpy()
        confidence = torch.cat(self.confidences[level]).numpy()
        return pd.DataFrame(
            {
                "dataset_index": range(len(y_true)),
                "image_path": self.image_paths,
                "bbox": self.bboxes,
                "true_class_id": y_true,
                "predicted_class_id": y_pred,
                "confidence": confidence,
                "is_correct": y_true == y_pred,
            }
        )

    def compute(self):
        class_results = {
            level: self.analyze_classes(level)
            for level in self.levels
        }

        macro_f1_scores = {
            level: df["f1"].mean() for level, df in class_results.items()
        }

        return {
            "classes": class_results,
            "macro_f1": macro_f1_scores,
            "misclassifications": {
                level: self.analyze_misclassifications(level)
                for level in self.levels
            },
            "all_predictions": {
                level: self.analyze_predictions(level)
                for level in self.levels
            },
            "correct_examples": {
                level: self.analyze_correct_examples(level)
                for level in self.levels
            },

        }
    def update_logit_distributions(self, distributions):
        for level, sources in distributions.items():

            if level not in self.logit_distributions:
                self.logit_distributions[level] = {}

            for source, logits in sources.items():

                if source not in self.logit_distributions[level]:
                    self.logit_distributions[level][source] = []

                self.logit_distributions[level][source].append(
                    logits.detach().cpu()
                )
    def save_logit_distributions(self, output_dir, dataset_key):
        for level, sources in self.logit_distributions.items():

            arrays = {
                source: torch.cat(batches, dim=0).numpy()
                for source, batches in sources.items()
            }

            arrays["targets"] = torch.cat(
                self.targets[level]
            ).numpy()

            arrays["dataset_index"] = np.arange(
                len(arrays["targets"])
            )

            output_path = (
                output_dir
                / f"{dataset_key}_{level}_ca_logits.npz"
            )

            np.savez_compressed(output_path, **arrays)

            print(f"Saved logits: {output_path}")

    def save(self, results, mappings, output_dir, dataset_key):         
        # Print and save macro F1 summary
        print(f"\n--- Macro F1 Scores for {dataset_key} ---")
        macro_f1_data = []
        for level, score in results["macro_f1"].items():
            print(f"{level.upper()} Macro F1: {score:.4f}")
            macro_f1_data.append({"level": level, "macro_f1": score})
            
        summary_df = pd.DataFrame(macro_f1_data)
        summary_df.to_csv(
            output_dir / f"{dataset_key}_macro_f1_summary.csv",
            index=False
        )

        for level, df in results["classes"].items():
    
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
    
            print(f"\n{level.upper()} Hardest classes")
            print(hard_classes.to_string(index=False))
    
        for level in mappings:
            id_to_name = {
                idx: name for name, idx in mappings[level].items()
            }

            mistakes = results["misclassifications"][level].copy()
            all_predictions = results["all_predictions"][level].copy()
            correct_examples = results["correct_examples"][level].copy()
    
            mistakes[f"true_{level}"] = mistakes["true_class_id"].map(id_to_name)
            mistakes[f"predicted_{level}"] = mistakes["predicted_class_id"].map(id_to_name)
            all_predictions[f"true_{level}"] = all_predictions[
                "true_class_id"
            ].map(id_to_name)
            all_predictions[f"predicted_{level}"] = all_predictions[
                "predicted_class_id"
            ].map(id_to_name)
            correct_examples[f"true_{level}"] = correct_examples["true_class_id"].map(id_to_name)
    
            mistakes.to_csv(
                output_dir / f"{dataset_key}_{level}_misclassifications.csv",
                index=False
            )
            all_predictions.to_csv(
                output_dir / f"{dataset_key}_{level}_all_predictions.csv",
                index=False,
            )
            correct_examples.to_csv(
                output_dir / f"{dataset_key}_{level}_correct_examples.csv",
                index=False
            )

        if self.logit_distributions:
            self.save_logit_distributions(
                output_dir,
                dataset_key,
            )

        
        
        print(f"\nAnalysis for {dataset_key} saved to: {output_dir}")