import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[3]))

import torch
import torch.nn as nn
import torch.nn.functional as F

from modeling.models.consistency_aware import CAFL
from modeling.train.abstract_trainer import AbstractTrainer

class ConsistencyAwareTrainer(AbstractTrainer):
    def __init__(
        self,
        model,
        optimizer,
        num_epochs,
        checkpoint_dir,
        prediction_tree,
        run_id: str,
        hierarchy_matrices,
        sample_counts,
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
        self.ce_criterion = nn.CrossEntropyLoss()
        self.cafl_criterion = CAFL(hierarchy_matrices, sample_counts).to(self.device)
        self.alpha_de = 0.5
        self.beta_in = 0.5

    def _compute_loss(self, preds, targets) -> torch.Tensor:
        ce_losses = {
            level: self.ce_criterion(preds[level], targets[level])
            for level in self.levels
        }
        ce_loss_total = torch.stack(list(ce_losses.values())).sum()
        logits = [preds[level] for level in self.levels]
        cafl_in, cafl_de = self.cafl_criterion(logits)
        cafl_loss = self.alpha_de * cafl_de + self.beta_in * cafl_in
        return ce_loss_total + cafl_loss

    def _prepare_predictions_for_metrics(self, preds):
        return self._apply_test_time_ensemble(preds, temperature=2.0)

    @torch.no_grad()
    def _apply_test_time_ensemble(self, preds_dict, temperature=2.0):
        """
        Applies Eq. 11 from the paper. 
        Converts logits to probabilities and ensembles parent predictions with induced child predictions.
        """
        ensembled_preds = {}
        
        # Logits for the 4 levels
        logits = [
            preds_dict['order'], 
            preds_dict['family'], 
            preds_dict['genus'], 
            preds_dict['species']
        ]
        
        # We only loop up to K-1 (Order, Family, Genus) because Species has no child
        for k in range(3): 
            level_name = self.levels[k]
            parent_logits = logits[k]
            child_logits = logits[k+1]
            
            # Get the binary hierarchy matrix for this specific level (e.g. Order->Family)
            # Shape: (Num_Parent_Classes, Num_Child_Classes)
            H = self.cafl_criterion.H_matrices[k]
            
            # 1. Standard Parent Probabilities (First half of Eq. 11)
            P_parent = F.softmax(parent_logits, dim=-1)
            
            # 2. Induced Parent Probabilities (Second half of Eq. 11)
            # child_logits @ H.T sums the child logits into the parent's shape
            induced_logits = child_logits @ H.T
            P_induced = F.softmax(induced_logits / temperature, dim=-1)
            # diff ensemble version: Aggregate temperature-scaled child probabilities by parent.
            #P_child = F.softmax(child_logits / temperature, dim=-1)
            #P_induced = P_child @ H.T
            
            # 3. Final Ensemble (Eq. 11)
            ensembled_preds[level_name] = 0.5 * (P_parent + P_induced)
            
        # For the final level (Species), we just apply standard Softmax since it has no children
        ensembled_preds['species'] = F.softmax(logits[3], dim=-1)
        
        return ensembled_preds
