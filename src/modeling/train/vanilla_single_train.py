import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[3]))
import torch
import torch.nn as nn
from abc import ABC, abstractmethod
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms.functional as transformsF
import torch.optim.lr_scheduler as lr_scheduler
from torch.utils.data import DataLoader
from modeling.metrics.metrics import HierarchicalMetricSuite
from modeling.metrics.model_analyzer import ModelAnalyzer

class AbstractTrainer(ABC):
    @abstractmethod
    def fit(self, trainloader, valloader):
        pass

    @abstractmethod
    def train_epoch(self, trainloader) -> None:
        """
        Trains the model on the provided dataset.
        """
        pass

    @abstractmethod
    def evaluate_epoch(self, valloader) -> dict:
        """
        Predict
        """
        pass

class VanillaSingleTrainer(AbstractTrainer):
    def __init__(self, model, optimizer, num_epochs, checkpoint_dir, prediction_tree):
        self.model = model
        self.optimizer = optimizer
        self.num_epochs = num_epochs
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        #self.model = model.to(self.device)
        self.criterion = nn.CrossEntropyLoss()
        self.levels = ["order", "family", "genus", "species"]
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.start_epoch = 0
        self.best_val_loss = float("inf")
        self.history = []
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=num_epochs,
            eta_min=0.0,
        )
        
        class_counts = self.model.class_count_dict
        #self.prediction_tree = prediction_tree
        prediction_tree_tensor = torch.tensor(prediction_tree, device=self.device)
        self.metrics = HierarchicalMetricSuite(self.device, class_counts, prediction_tree_tensor)
        self.analyzer = ModelAnalyzer()
        

    def fit(self, trainloader, valloader, resume_epoch=None):

        if resume_epoch is not None:
            if not self._check_checkpoint(resume_epoch):
                raise FileNotFoundError(
                    f"No checkpoint found for epoch {resume_epoch}"
                )

        self.metrics.reset() # Clear metrics before starting

        for epoch in range(self.start_epoch, self.num_epochs):

            train_metrics = self.train_epoch(trainloader)
            val_metrics = self.evaluate_epoch(valloader)
            epoch_metrics = {
                "epoch": epoch,
                "train": train_metrics,
                "val": val_metrics,
            }

            self.history.append(epoch_metrics)
            self._print_epoch_metrics(epoch_metrics)

            self.scheduler.step()

            is_best = val_metrics["loss"] < self.best_val_loss
            
            if is_best:
                self.best_val_loss = val_metrics["loss"]
                self._save_checkpoint(
                    epoch=epoch,
                    val_loss=val_metrics["loss"], 
                    is_best=True
                )

            # create a checkpoint every 20 epochs and at the end of training
            if (epoch + 1) % 5 == 0 or (epoch + 1) == self.num_epochs:
                self._save_checkpoint(
                    epoch=epoch,
                    val_loss=val_metrics["loss"]
                )

        return self.history

   
    def train_epoch(self, trainloader):
        self.model.train()
        self.metrics.reset()
    

        running_loss = 0.0
        correct = {level: 0 for level in self.levels}
        total = {level: 0 for level in self.levels}
        
        for inputs, targets in trainloader:
            inputs = inputs.to(self.device)
            targets = {
                level: target.to(self.device)
                for level, target in targets.items()
            }

            self.optimizer.zero_grad()

            preds = self.model(inputs)
            losses = {
                level: self.criterion(preds[level], targets[level])
                for level in self.levels
            }

            loss = torch.stack(list(losses.values())).sum()

            loss.backward()
            self.optimizer.step()

            running_loss += loss.item()

            for level in self.levels:
                predicted = preds[level].argmax(dim=1)

                total[level] += targets[level].size(0)
                correct[level] += (
                    predicted == targets[level]
                ).sum().item()        

            self.metrics.update(preds, targets, loss)
         
        metrics = self.metrics.compute()

        return metrics

    @torch.no_grad()
    def evaluate_epoch(self, valloader, analyze=False):
        self.model.eval()
        self.metrics.reset()

        if analyze:
            self.analyzer.reset()

        running_loss = 0
        correct = {level: 0 for level in self.levels}
        total = {level: 0 for level in self.levels}

        for inputs, targets in valloader:
            inputs = inputs.to(self.device)
            targets = {
                level: target.to(self.device)
                for level, target in targets.items()
            }

            preds = self.model(inputs)
            losses = {
                level: self.criterion(preds[level], targets[level])
                for level in self.levels
            }

            loss = torch.stack(list(losses.values())).sum()

            running_loss += loss.item()

            self.metrics.update(preds, targets, loss)

            if analyze:
                self.analyzer.update(preds, targets)

        metrics = self.metrics.compute()

        if analyze:
            return metrics, self.analyzer.compute()

        return metrics


    def _save_checkpoint(self, epoch, val_loss, is_best=False):
        
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "best_val_loss": self.best_val_loss,
            "current_val_loss": val_loss,
            "history": self.history,
        }

        if is_best:
            checkpoint_path = (
                self.checkpoint_dir / f"best_checkpoint_epoch_{epoch + 1}.pt"
            )
        else:
            checkpoint_path = (
                self.checkpoint_dir / f"checkpoint_epoch_{epoch + 1}.pt"
            )

        torch.save(checkpoint, checkpoint_path)

        if is_best:
            print(f"Best checkpoint saved at epoch {epoch + 1}")
        else:
            print(f"Checkpoint saved at epoch {epoch + 1}")

    def _check_checkpoint(self, epoch):
        checkpoint_path = (
            self.checkpoint_dir / f"checkpoint_epoch_{epoch}.pt"
        )

        if not checkpoint_path.exists():
            checkpoint_path = (
                self.checkpoint_dir / f"best_checkpoint_epoch_{epoch}.pt"
            )
            
        if not checkpoint_path.exists():
            return False

        checkpoint = torch.load(
            checkpoint_path,
            map_location=self.device,
            weights_only=True
        )

        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

        self.scheduler.load_state_dict(
            checkpoint["scheduler_state_dict"]
        )

        self.start_epoch = checkpoint["epoch"] + 1
        self.best_val_loss = checkpoint["best_val_loss"]
        self.history = checkpoint["history"]

        print(
            f"Checkpoint loaded from epoch {epoch + 1}. "
            f"Resuming at epoch {self.start_epoch + 1}."
        )

        return True

    def _print_epoch_metrics(self, metrics, eval_only = False):
        epoch = metrics["epoch"]

        print(f"\nEpoch {epoch+1}")
        print("-" * 40)

        for metric_name in metrics["val"]:
            if eval_only: 
                val_value = metrics["val"][metric_name]
                print(
                        f"{metric_name:<15} "
                        f"Val: {val_value:.4f}"
                    )
            else:
                train_value = metrics["train"][metric_name]
                val_value = metrics["val"][metric_name]

                print(
                    f"{metric_name:<15} "
                    f"Train: {train_value:.4f} | "
                    f"Val: {val_value:.4f}"
                )

        # print(f"\nEpoch {epoch + 1}/{self.num_epoc = metrics['order_acc']hs}")
        # print(
        #     f"  Loss:    "
        #     f"train={train['loss']:.4f}  "
        #     f"val={val['loss']:.4f}"
        # )

        # for level in self.levels:
        #     print(
        #         f"  {level:7s}: "
        #         f"train={train['accuracies'][level]:6.2f}%  "
        #         f"val={val['accuracies'][level]:6.2f}%"
        #     )

    def evaluate(self, valloader, epoch):
        self.model.eval()
        self.metrics.reset()

        val_metrics = self.evaluate_epoch(valloader)
        metrics = {
            "epoch": epoch-1,
            "val": val_metrics,
        }

        self._print_epoch_metrics(metrics, eval_only=True)
        return metrics

    def analyze(self, dataloader):
        metrics, analysis = self.evaluate_epoch(
            dataloader,
            analyze=True
        )

        return {
            "metrics": metrics,
            "analysis": analysis
        }
    

