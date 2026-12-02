import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[3]))

import torch
import torch.nn as nn
import torch.nn.functional as F

from modeling.models.consistency_aware import CAFL
from modeling.metrics.metrics import HierarchicalMetricSuite
from modeling.result_paths import ca_prediction_mode
from modeling.train.abstract_trainer import AbstractTrainer

class ConsistencyAwareTrainer(AbstractTrainer):
    prediction_distribution_temperatures = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
    prediction_distribution_bin_count = 20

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
        use_test_time_ensemble: bool = True,
        alpha_de: float = 0.5,
        beta_in: float = 0.5,
        early_stopping_metric: str = "loss",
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
            early_stopping_metric,
        )
        self.ce_criterion = nn.CrossEntropyLoss()
        self.cafl_criterion = CAFL(hierarchy_matrices, sample_counts).to(self.device)
        self.alpha_de = alpha_de
        self.beta_in = beta_in
        self.use_test_time_ensemble = use_test_time_ensemble
        self.last_loss_components = None

    def _compute_loss(self, preds, targets) -> torch.Tensor:
        ce_losses = {
            level: self.ce_criterion(preds[level], targets[level])
            for level in self.levels
        }
        ce_loss_total = torch.stack(list(ce_losses.values())).sum()
        logits = [preds[level] for level in self.levels]
        cafl_in, cafl_de = self.cafl_criterion(logits)
        
        weighted_loss_de = self.alpha_de * cafl_de
        weighted_loss_in = self.beta_in * cafl_in
        cafl_loss = weighted_loss_de + weighted_loss_in
        
        total_loss = ce_loss_total + cafl_loss
        
        self.last_loss_components = {
            'loss_ce': self._to_number(ce_loss_total),
            'loss_de': self._to_number(cafl_de),
            'loss_in': self._to_number(cafl_in),
            'weighted_loss_de': self._to_number(weighted_loss_de),
            'weighted_loss_in': self._to_number(weighted_loss_in),
            'loss_total': self._to_number(total_loss),
        }
        
        return total_loss

    @staticmethod
    def _to_number(value):
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().item()
        return float(value)

    def _prepare_predictions_for_metrics(self, preds):
        if not self.use_test_time_ensemble:
            return preds
        return self._apply_test_time_ensemble(preds, temperature=2.0)

    @torch.no_grad()
    def _prediction_distribution_histograms(self, preds):
        histograms = {}
        bin_count = self.prediction_distribution_bin_count

        for level_index, level in enumerate(self.levels[:-1]):
            parent_logits = preds[level]
            child_logits = preds[self.levels[level_index + 1]]
            hierarchy = self.cafl_criterion.H_matrices[level_index]
            classifier_confidence = F.softmax(
                parent_logits, dim=-1
            ).amax(dim=-1)
            classifier_counts = torch.histc(
                classifier_confidence,
                bins=bin_count,
                min=0.0,
                max=1.0,
            )
            histograms[(level, "classifier", 1.0)] = (
                classifier_counts.to(torch.int64).cpu().numpy()
            )

            induced_logits = child_logits @ hierarchy.T
            for temperature in self.prediction_distribution_temperatures:
                induced_confidence = F.softmax(
                    induced_logits / temperature,
                    dim=-1,
                ).amax(dim=-1)
                induced_counts = torch.histc(
                    induced_confidence,
                    bins=bin_count,
                    min=0.0,
                    max=1.0,
                )
                histograms[(level, "induced", temperature)] = (
                    induced_counts.to(torch.int64).cpu().numpy()
                )

        return histograms

    def _results_dir(self, output_dir):
        return super()._results_dir(output_dir) / ca_prediction_mode(
            not self.use_test_time_ensemble
        )

    @torch.no_grad()
    def compare_prediction_modes(self, dataloader):
        """Return raw and ensembled metrics on the same evaluation batches."""
        self.model.eval()
        raw_metrics = HierarchicalMetricSuite(
            self.device,
            dict(self.model.class_count_dict),
            self.metrics.prediction_tree_tensor,
        )
        ensemble_metrics = HierarchicalMetricSuite(
            self.device,
            dict(self.model.class_count_dict),
            self.metrics.prediction_tree_tensor,
        )

        for inputs, targets, _ in dataloader:
            inputs = inputs.to(self.device)
            targets = {
                level: target.to(self.device)
                for level, target in targets.items()
            }
            predictions = self.model(inputs)
            loss = self._compute_loss(predictions, targets)
            raw_metrics.update(predictions, targets, loss)
            ensemble_predictions = self._apply_test_time_ensemble(predictions)
            ensemble_metrics.update(ensemble_predictions, targets, loss)

        return {
            "raw": raw_metrics.compute(),
            "ensemble": ensemble_metrics.compute(),
        }

    @torch.no_grad()
    def _apply_test_time_ensemble(self, preds_dict, temperature=2.0):
        """Apply Eq. 11 by averaging parent and temperature-scaled induced probabilities."""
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
            
            parent_probabilities = F.softmax(parent_logits, dim=-1)
            induced_parent_logits = child_logits @ H.T
            induced_probabilities = F.softmax(
                induced_parent_logits / temperature,
                dim=-1,
            )
            ensembled_preds[level_name] = 0.5 * (
                parent_probabilities + induced_probabilities
            )
            
        # For the final level (Species), we just apply standard Softmax since it has no children
        ensembled_preds['species'] = F.softmax(logits[3], dim=-1)
        
        return ensembled_preds

    def _save_checkpoint(self, epoch, val_loss, is_best=False):
        """Save checkpoint with loss components and hyperparameters."""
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
            "hyperparameters": {
                "alpha_de": self.alpha_de,
                "beta_in": self.beta_in,
                "use_test_time_ensemble": self.use_test_time_ensemble,
            },
            "loss_components": self.last_loss_components,
        }
        prefix = "best_checkpoint" if is_best else "checkpoint"
        checkpoint_path = self.checkpoint_dir / f"{prefix}_epoch_{epoch + 1}.pt"
        torch.save(checkpoint, checkpoint_path)
        label = "Best checkpoint" if is_best else "Checkpoint"
        print(f"{label} saved at epoch {epoch + 1}")

    @torch.no_grad()
    def _collect_logit_distributions(self, preds):
        distributions = {}

        for k, level in enumerate(self.levels[:-1]):
            parent_logits = preds[level]
            child_logits = preds[self.levels[k + 1]]

            H = self.cafl_criterion.H_matrices[k]

            induced_logits = child_logits @ H.T
            scaled_logits = induced_logits / 2.0

            distributions[level] = {
                "classifier": parent_logits.detach().float().cpu(),
                "raw_induced": induced_logits.detach().float().cpu(),
                "scaled_induced": scaled_logits.detach().float().cpu(),
            }

        return distributions

