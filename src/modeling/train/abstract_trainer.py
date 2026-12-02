

from abc import ABC, abstractmethod
import math
from pathlib import Path
from typing import cast

import pandas as pd
import torch

from modeling.metrics.metrics import HierarchicalMetricSuite
from modeling.metrics.model_analyzer import ModelAnalyzer


class AbstractTrainer(ABC):
    levels = ["order", "family", "genus", "species"]

    def __init__(
        self,
        model,
        optimizer,
        num_epochs,
        checkpoint_dir,
        prediction_tree,
        run_id: str,
        patience: int = 10,
        min_delta: float = 0.01,
        early_stopping_metric: str = "loss",
    ):
        if early_stopping_metric not in {"loss", "hier_macro_f1"}:
            raise ValueError(
                "early_stopping_metric must be 'loss' or 'hier_macro_f1'"
            )

        self.model = model
        self.optimizer = optimizer
        self.num_epochs = num_epochs
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.checkpoint_dir = Path(checkpoint_dir) / run_id
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id
        self.start_epoch = 0
        self.best_val_loss = float("inf")
        self.early_stopping_metric = early_stopping_metric
        self.best_early_stopping_value = self._initial_monitor_value()
        self.loaded_checkpoint_early_stopping_metric = None
        self.patience = patience
        self.min_delta = min_delta
        self.epochs_without_improvement = 0
        self.history = []

        scheduler_patience = max(1, patience // 2 - 1)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=scheduler_patience,
            threshold=min_delta,
            threshold_mode="abs",
            min_lr=1e-6,
        )

        class_counts = model.class_count_dict
        prediction_tree_tensor = torch.tensor(prediction_tree, device=self.device)
        self.metrics = HierarchicalMetricSuite(
            self.device, class_counts, prediction_tree_tensor
        )
        self.analyzer = ModelAnalyzer(class_counts, prediction_tree_tensor)

    def fit(self, trainloader, valloader, resume_epoch=None):
        if resume_epoch is not None:
            if not self._check_checkpoint(resume_epoch - 1):
                raise FileNotFoundError(
                    f"No checkpoint found for epoch {resume_epoch}"
                )
            if (
                self.loaded_checkpoint_early_stopping_metric
                != self.early_stopping_metric
            ):
                raise ValueError(
                    "Cannot resume with early-stopping metric "
                    f"{self.early_stopping_metric!r}; checkpoint was saved "
                    f"with {self.loaded_checkpoint_early_stopping_metric!r}."
                )

        self.metrics.reset()
        for epoch in range(self.start_epoch, self.num_epochs):
            train_metrics = self.train_epoch(trainloader)
            val_metrics = cast(dict[str, float], self.evaluate_epoch(valloader))
            epoch_metrics = {
                "epoch": epoch,
                "train": train_metrics,
                "val": val_metrics,
            }
            self.history.append(epoch_metrics)
            self._print_epoch_metrics(epoch_metrics)

            if self.early_stopping_metric not in val_metrics:
                raise KeyError(
                    "Validation metrics do not contain the configured "
                    f"early-stopping metric {self.early_stopping_metric!r}."
                )
            current_monitor_value = float(
                self._to_number(val_metrics[self.early_stopping_metric])
            )
            if not math.isfinite(current_monitor_value):
                raise ValueError(
                    f"Validation metric {self.early_stopping_metric!r} is "
                    f"not finite at epoch {epoch + 1}: {current_monitor_value}"
                )

            current_val_loss = float(self._to_number(val_metrics["loss"]))
            self.best_val_loss = min(self.best_val_loss, current_val_loss)
            self.scheduler.step(current_val_loss)
            current_lr = self.optimizer.param_groups[0]["lr"]
            print(f"Learning rate: {current_lr:.8f}")

            is_best = self._is_monitor_improved(
                current_monitor_value,
                self.best_early_stopping_value,
            )
            if is_best:
                self.best_early_stopping_value = current_monitor_value
                self.epochs_without_improvement = 0
                self._save_checkpoint(epoch, current_val_loss, is_best=True)
            else:
                self.epochs_without_improvement += 1

            if (epoch + 1) % 5 == 0 or (epoch + 1) == self.num_epochs:
                self._save_checkpoint(epoch, val_metrics["loss"])

            if self.epochs_without_improvement >= self.patience:
                print(
                    f"\nEarly stopping at epoch {epoch + 1}. "
                    f"No improvement for {self.patience} epochs. "
                    f"Best validation {self.early_stopping_metric}: "
                    f"{self.best_early_stopping_value:.4f}"
                )
                if (epoch + 1) % 5 != 0 and (epoch + 1) != self.num_epochs:
                    self._save_checkpoint(epoch, val_metrics["loss"])
                break

        return self.history

    def _initial_monitor_value(self):
        return (
            float("inf")
            if self.early_stopping_metric == "loss"
            else float("-inf")
        )

    def _is_monitor_improved(self, current_value, best_value):
        if self.early_stopping_metric == "loss":
            return current_value < best_value - self.min_delta
        return current_value > best_value + self.min_delta

    def train_epoch(self, trainloader):
        self.model.train()
        self.metrics.reset()

        for inputs, targets, _ in trainloader:
            inputs = inputs.to(self.device)
            targets = {
                level: target.to(self.device)
                for level, target in targets.items()
            }
            self.optimizer.zero_grad()
            preds = self.model(inputs)
            loss = self._compute_loss(preds, targets)
            loss.backward()
            self.optimizer.step()
            self.metrics.update(preds, targets, loss)

        return self.metrics.compute()

    @torch.no_grad()
    def evaluate_epoch(self, valloader, analyze=False):
        self.model.eval()
        self.metrics.reset()

        if analyze:
            self.analyzer.reset()

        for inputs, targets, metadata in valloader:
            inputs = inputs.to(self.device)
            targets = {
                level: target.to(self.device)
                for level, target in targets.items()
            }

            preds = self.model(inputs)

            # Collect logits before softmax
            if analyze:
                logit_distributions = (
                    self._collect_logit_distributions(preds)
                )

                if logit_distributions:
                    self.analyzer.update_logit_distributions(
                        logit_distributions
                    )

            loss = self._compute_loss(preds, targets)
            metric_preds = self._prepare_predictions_for_metrics(preds)
            self.metrics.update(metric_preds, targets, loss)

            if analyze:
                self.analyzer.update(metric_preds, targets, metadata)

                distribution_histograms = (
                    self._prediction_distribution_histograms(preds)
                )

                if distribution_histograms:
                    self.analyzer.update_prediction_distribution_histograms(
                        distribution_histograms
                    )

        metrics = self.metrics.compute()

        if analyze:
            return metrics, self.analyzer.compute()

        return metrics

    @abstractmethod
    def _compute_loss(self, preds, targets) -> torch.Tensor:
        pass

    def _prepare_predictions_for_metrics(self, preds):
        return preds

    def _prediction_distribution_histograms(self, preds):
        return None
    def _collect_logit_distributions(self, preds):
        return None

    def _save_checkpoint(self, epoch, val_loss, is_best=False):
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "best_val_loss": self.best_val_loss,
            "early_stopping_metric": self.early_stopping_metric,
            "best_early_stopping_value": self.best_early_stopping_value,
            "current_val_loss": val_loss,
            "history": self.history,
            "epochs_without_improvement": self.epochs_without_improvement,
        }
        prefix = "best_checkpoint" if is_best else "checkpoint"
        checkpoint_path = self.checkpoint_dir / f"{prefix}_epoch_{epoch + 1}.pt"
        torch.save(checkpoint, checkpoint_path)
        label = "Best checkpoint" if is_best else "Checkpoint"
        print(f"{label} saved at epoch {epoch + 1}")

    def _check_checkpoint(self, epoch):
        checkpoint_path = self.checkpoint_dir / f"checkpoint_epoch_{epoch + 1}.pt"
        if not checkpoint_path.exists():
            checkpoint_path = self.checkpoint_dir / f"best_checkpoint_epoch_{epoch + 1}.pt"
        if not checkpoint_path.exists():
            return False

        checkpoint = torch.load(
            checkpoint_path, map_location=self.device, weights_only=True
        )
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        self.start_epoch = checkpoint["epoch"] + 1
        self.best_val_loss = checkpoint["best_val_loss"]
        self.loaded_checkpoint_early_stopping_metric = checkpoint.get(
            "early_stopping_metric",
            "loss",
        )
        self.best_early_stopping_value = checkpoint.get(
            "best_early_stopping_value",
            self.best_val_loss,
        )
        self.history = checkpoint["history"]
        self.epochs_without_improvement = checkpoint.get(
            "epochs_without_improvement", 0
        )
        print(
            f"Checkpoint loaded from: {checkpoint_path.resolve()}\n"
            f"Checkpoint loaded from epoch {epoch + 1}. "
            f"Resuming at epoch {self.start_epoch + 1}."
        )
        return True

    def load_for_evaluation(self, epoch=None):
        if epoch is not None:
            if not self._check_checkpoint(epoch - 1):
                raise FileNotFoundError(f"No checkpoint found for epoch {epoch}")
            return epoch, self.history

        best_checkpoints = list(self.checkpoint_dir.glob("best_checkpoint_epoch_*.pt"))
        if not best_checkpoints:
            raise FileNotFoundError("No best checkpoint found")
        best_checkpoint_path = max(
            best_checkpoints,
            key=lambda path: int(path.stem.rsplit("_", 1)[-1]),
        )
        evaluate_at = int(best_checkpoint_path.stem.rsplit("_", 1)[-1])
        best_checkpoint = torch.load(
            best_checkpoint_path, map_location=self.device, weights_only=True
        )
        self.model.load_state_dict(best_checkpoint["model_state_dict"])

        history_checkpoints = list(self.checkpoint_dir.glob("checkpoint_epoch_*.pt")) + best_checkpoints
        latest_history_checkpoint = max(
            history_checkpoints,
            key=lambda path: int(path.stem.rsplit("_", 1)[-1]),
        )
        history_checkpoint = (
            best_checkpoint
            if latest_history_checkpoint == best_checkpoint_path
            else torch.load(
                latest_history_checkpoint,
                map_location=self.device,
                weights_only=True,
            )
        )
        self.history = history_checkpoint.get("history", [])
        print(
            f"Best checkpoint loaded from: {best_checkpoint_path.resolve()}\n"
            f"Loaded best checkpoint from epoch {evaluate_at}"
        )
        return evaluate_at, self.history

    def _print_epoch_metrics(self, metrics, eval_only=False):
        epoch = metrics["epoch"]
        print(f"\nEpoch {epoch + 1}")
        print("-" * 40)
        for metric_name, val_value in metrics["val"].items():
            if eval_only:
                print(f"{metric_name:<15} Val: {val_value:.4f}")
            else:
                train_value = metrics["train"][metric_name]
                print(
                    f"{metric_name:<15} Train: {train_value:.4f} | "
                    f"Val: {val_value:.4f}"
                )

    def evaluate(self, valloader, epoch):
        metrics = {
            "epoch": epoch - 1,
            "val": self.evaluate_epoch(valloader),
        }
        self._print_epoch_metrics(metrics, eval_only=True)
        return metrics

    def analyze(self, dataloader):
        metrics, analysis = self.evaluate_epoch(dataloader, analyze=True)
        return {"metrics": metrics, "analysis": analysis}

    def _results_dir(self, output_dir):
        return Path(output_dir) / self.run_id

    def save_analysis(self, results, mappings, output_dir, dataset_key):
        analysis = results.get("analysis", results)
        output_dir = self._results_dir(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        self.analyzer.save(analysis, mappings, output_dir, dataset_key)

    def _to_number(self, value):
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().item()
        if hasattr(value, "item"):
            return value.item()
        return value

    def save_evaluation_histories(
        self,
        val_history,
        training_history,
        evaluate_at,
        output_dir,
        test_histories=None,
        test_subset_histories=None,
    ):
        output_dir = self._results_dir(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        test_histories = test_histories or {}
        test_subset_histories = test_subset_histories or {}

        if "val" in val_history:
            val_metrics = val_history["val"]
            validation_epoch = self._to_number(
                val_history.get("epoch", evaluate_at - 1)
            ) + 1
        else:
            val_metrics = val_history
            validation_epoch = evaluate_at
        val_history_rows = [{
            "epoch": validation_epoch,
            **{name: self._to_number(value) for name, value in val_metrics.items()},
        }]
        loss_history_rows = [
            {
                "epoch": self._to_number(entry["epoch"]) + 1,
                "train_loss": self._to_number(entry["train"]["loss"]),
                "val_loss": self._to_number(entry["val"]["loss"]),
            }
            for entry in training_history
        ]
        pd.DataFrame(val_history_rows).to_csv(
            output_dir / "val_history.csv", index=False
        )
        pd.DataFrame(
            loss_history_rows, columns=["epoch", "train_loss", "val_loss"]
        ).to_csv(output_dir / "loss_history.csv", index=False)

        for subset_key, history_row in test_subset_histories.items():
            subset_metrics = history_row.get("val", history_row)
            subset_row = {
                "epoch": self._to_number(
                    history_row.get("epoch", evaluate_at - 1)
                ) + 1,
                **{
                    name: self._to_number(value)
                    for name, value in subset_metrics.items()
                },
            }
            pd.DataFrame([subset_row]).to_csv(
                output_dir / f"test_subset_history_{subset_key}.csv", index=False
            )
        for dataset_key, history_row in test_histories.items():
            test_metrics = history_row.get("val", history_row)
            test_row = {
                "epoch": self._to_number(
                    history_row.get("epoch", evaluate_at - 1)
                ) + 1,
                **{name: self._to_number(value) for name, value in test_metrics.items()},
            }
            pd.DataFrame([test_row]).to_csv(
                output_dir / f"test_history_{dataset_key}.csv", index=False
            )
        print(f"Evaluation histories saved to: {output_dir}")
