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

class AbstractTrainer(ABC):
    @abstractmethod
    def fit(self, trainloader, testloader):
        pass

    @abstractmethod
    def train_epoch(self, trainloader) -> None:
        """
        Trains the model on the provided dataset.
        """
        pass

    @abstractmethod
    def evaluate_epoch(self, testloader) -> dict:
        """
        Predict
        """
        pass

class VanillaSingleTrainer(AbstractTrainer):
    def __init__(self, model, optimizer, num_epochs, checkpoint_dir):
        self.model = model
        self.optimizer = optimizer
        self.num_epochs = num_epochs
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.criterion = nn.CrossEntropyLoss()
        self.levels = ["order", "family", "genus", "species"]
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.start_epoch = 0
        self.best_test_loss = float("inf")
        self.history = []
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=num_epochs,
            eta_min=0.0,
        )

    def fit(self, trainloader, testloader, resume_epoch=None):

        if resume_epoch is not None:
            if not self._check_checkpoint(resume_epoch):
                raise FileNotFoundError(
                    f"No checkpoint found for epoch {resume_epoch}"
                )

        for epoch in range(self.start_epoch, self.num_epochs):

            train_metrics = self.train_epoch(trainloader)
            test_metrics = self.evaluate_epoch(testloader)
            epoch_metrics = {
                "epoch": epoch,
                "train": train_metrics,
                "test": test_metrics,
            }

            self.history.append(epoch_metrics)
            self._print_epoch_metrics(epoch_metrics)

            self.scheduler.step()

            is_best = test_metrics["loss"] < self.best_test_loss
            
            if is_best:
                self.best_test_loss = test_metrics["loss"]
                self._save_checkpoint(
                    epoch=epoch,
                    test_loss=test_metrics["loss"], 
                    is_best=True
                )

            # create a checkpoint every 20 epochs and at the end of training
            if (epoch + 1) % 5 == 0 or (epoch + 1) == self.num_epochs:
                self._save_checkpoint(
                    epoch=epoch,
                    test_loss=test_metrics["loss"]
                )

        return self.history

   
    def train_epoch(self, trainloader):
        self.model.train()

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

        accuracies = {
            level: 100.*correct[level]/total[level]
            for level in self.levels
        }

        train_loss = running_loss / len(trainloader)

        return {
            "loss": train_loss,
            "accuracies": accuracies,
        }

    @torch.no_grad()
    def evaluate_epoch(self, testloader):
        self.model.eval()

        running_loss = 0
        correct = {level: 0 for level in self.levels}
        total = {level: 0 for level in self.levels}

        for inputs, targets in testloader:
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

            for level in self.levels:
                predicted = preds[level].argmax(dim=1)

                total[level] += targets[level].size(0)
                correct[level] += (
                    predicted == targets[level]
                ).sum().item()        
        
        accuracies = {
            level: 100.*correct[level]/total[level]
            for level in self.levels
        }
    
        test_loss = running_loss / len(testloader)

        return {
            "loss": test_loss,
            "accuracies": accuracies,
        }


    def _save_checkpoint(self, epoch, test_loss, is_best=False):
        
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "best_test_loss": self.best_test_loss,
            "current_test_loss": test_loss,
            "history": self.history,
        }

        checkpoint_name = (
            "best_checkpoint.pt" if is_best else "checkpoint_latest.pt"
        )
        checkpoint_path = self.checkpoint_dir / checkpoint_name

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
            checkpoint_path = self.checkpoint_dir / "checkpoint_latest.pt"
            if not checkpoint_path.exists():
                return False

        checkpoint = torch.load(
            checkpoint_path,
            map_location=self.device,
            weights_only=True
        )

        if checkpoint["epoch"] + 1 != epoch:
            return False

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
        self.best_test_loss = checkpoint["best_test_loss"]
        self.history = checkpoint["history"]

        print(
            f"Checkpoint loaded from epoch {epoch}. "
            f"Resuming at epoch {self.start_epoch + 1}."
        )

        return True

    def _print_epoch_metrics(self, metrics):
        epoch = metrics["epoch"]
        train = metrics["train"]
        test = metrics["test"]

        print(f"\nEpoch {epoch + 1}/{self.num_epochs}")
        print(
            f"  Loss:    "
            f"train={train['loss']:.4f}  "
            f"test={test['loss']:.4f}"
        )

        for level in self.levels:
            print(
                f"  {level:7s}: "
                f"train={train['accuracies'][level]:6.2f}%  "
                f"test={test['accuracies'][level]:6.2f}%"
            )

    

