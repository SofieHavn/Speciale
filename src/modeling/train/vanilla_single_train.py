import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[3]))

import torch
import torch.nn as nn

from modeling.train.abstract_trainer import AbstractTrainer


class VanillaSingleTrainer(AbstractTrainer):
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
    ):
        super().__init__(
            model,
            optimizer,
            num_epochs,
            checkpoint_dir,
            prediction_tree,
            run_id,
            patience,
            min_delta,
        )
        self.criterion = nn.CrossEntropyLoss()

    def _compute_loss(self, preds, targets) -> torch.Tensor:
        losses = {
            level: self.criterion(preds[level], targets[level])
            for level in self.levels
        }
        return torch.stack(list(losses.values())).sum()
