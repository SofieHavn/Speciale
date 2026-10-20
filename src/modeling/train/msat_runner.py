import torch
from torch import nn
from models.MLP import MLP
from torch import optim
from torch.utils.data import DataLoader
import time
from pathlib import Path
from metrics.metrics import MSATMetricSuite
import pandas as pd
from datetime import datetime
from collections import defaultdict

def phylo_collate_fn(batch):
    """
    Handles batching for (attn_map, distmat, gt_tree, iq_tree) tuples.
    Tensors are stacked, but ETE3 trees are kept as a list.
    """
    attn_maps = torch.stack([item[0] for item in batch])
    distmats = torch.stack([item[1] for item in batch])
    # Keep trees as a list of strings or TreeNode objects
    gt_trees = [item[2] for item in batch]
    ordered_names = [item[3] for item in batch]
    sim_ids = [item[4] for item in batch]
    iq_trees = [item[5] for item in batch]

    return attn_maps, distmats, gt_trees, ordered_names, sim_ids, iq_trees


class MSATRunner():
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.criterion = nn.MSELoss()
        self.learning_rate = 1e-4
        self.model = None
        self.metrics = MSATMetricSuite(self.device)
        self.use_log_transform = None

    def train(self, model, dataset, epochs, batch_size, learning_rate, use_log_transform, save_dir, val_dataset):
        self.learning_rate = learning_rate
        self.model = model.to(self.device)
        self.use_log_transform = use_log_transform
        optimizer = optim.AdamW(self.model.parameters(), weight_decay=1e-2, lr=self.learning_rate, betas=(0.9, 0.999))
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=10, factor=0.5)

        # dataset is (BxMxMx144, gt distmat, gt tree, sim_id)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=phylo_collate_fn)
        dataloader_eval = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=phylo_collate_fn)

        print(f"--- Training for {epochs} epochs ---")

        self.model.train()
        self.metrics.reset() # Clear metrics before starting
        
        # start time
        t0 = time.time()
        epoch_t0 = time.time()
        
        training_losses = []  # List to store epoch losses
        
        for epoch in range(1, epochs+1):
            epoch_loss = 0.0
            print(f"--- Starting Epoch {epoch} ---")
            for attn_maps, distmats, trees, names, _ , _ in dataloader:
                
                attn_maps, distmats = attn_maps.to(self.device), distmats.to(self.device)
                optimizer.zero_grad()

                epsilon = 1e-6
                if self.use_log_transform:
                    target = torch.log(distmats + epsilon)
                else:
                    target = distmats

                if model.name == "CNN" or model.name == "CNN_Expanded":
                    attn_maps = attn_maps.permute(0, 3, 1, 2)
                    distmat_pred = self.model(attn_maps)
                else:                
                    distmat_pred = self.model(attn_maps).squeeze(-1)

                # Symmetrize predictions
                distmat_pred = (distmat_pred + distmat_pred.transpose(-1, -2)) / 2
                #loss = self.criterion(distmat_pred, distmats)
                mask = ~torch.eye(distmat_pred.size(-1), device=self.device).bool()
                mask = mask.unsqueeze(0).expand_as(distmat_pred)  # Expand mask to match batch size
                # Only compute loss on the relevant parts
                loss = self.criterion(distmat_pred[mask], target[mask])
                #loss = self.criterion(distmat_pred, target_log)
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item()
            
            # update scheduler 
            avg_loss = epoch_loss / len(dataloader)
            scheduler.step(avg_loss)
        
            # log epoch time  
            print(f"End of epoch {epoch}, Loss: {avg_loss:.6f}")
            t1 = time.time()
            epoch_time = t1 - epoch_t0
            print(f"Time taken for epoch: {epoch_time:.2f} seconds")
            
            # reset epoch timer for the next pass
            epoch_t0 = time.time()

            print(f"Current LR: {optimizer.param_groups[0]['lr']}")
            
            # Store loss for CSV
            epoch_data = {
                'epoch': epoch, 
                'loss': avg_loss, 
                'loss_proc': None,
                'rf_score': None,
                'mci_score': None,
                'kf_score': None, 
                'val_rf_score': None,
                'val_mci_score': None,
                'val_kf_score': None,
                'val_loss': None,
                'val_loss_proc': None,
                'time': epoch_time,
            }

            # Compute validation loss every epoch
            self.model.eval()
            self.metrics.reset()
            
            val_loss = 0.0
            val_loss_count = 0
            
            with torch.no_grad():
                for attn_maps, distmats, trees, names, _ , _ in dataloader_eval:
                    attn_maps = attn_maps.to(self.device)
                    distmats = distmats.to(self.device)
                    
                    epsilon = 1e-6
                    if self.use_log_transform:
                        target = torch.log(distmats + epsilon)
                    else:
                        target = distmats
                    
                    # forward pass
                    if model.name == "CNN" or model.name == "CNN_Expanded":
                        attn_maps = attn_maps.permute(0, 3, 1, 2)
                        preds = self.model(attn_maps)
                    else:
                        preds = self.model(attn_maps).squeeze(-1)
                    # Symmetrize predictions
                    preds = (preds + preds.transpose(-1, -2)) / 2
                    
                    # Compute loss in log space (exclude diagonal)
                    mask = ~torch.eye(preds.size(-1), device=self.device).bool()
                    mask = mask.unsqueeze(0).expand_as(preds)  # Expand mask to match batch size
                    val_loss += self.criterion(preds[mask], target[mask]).item()
                    val_loss_count += 1
                    
                    # Convert from log space to real distances for metrics
                    if self.use_log_transform:
                        preds = torch.exp(preds)
                    self.metrics.update(preds.to(self.device), distmats.cpu(), trees, names)
            
            # Compute and print validation loss
            avg_val_loss = val_loss / val_loss_count
            results = self.metrics.compute()
            log_print = "(log space - diagnoal excluded)" if use_log_transform else "(diagonal excluded)"
            print(f"Validation MSE {log_print}: {avg_val_loss:.6f}")
            print(f"Validation MSE (raw): {results['avg_mse_raw']:.4f}")
            print(f"Validation MSE (post-process): {results['avg_mse_proc']:.4f}")
            
            epoch_data['val_loss'] = avg_val_loss
            epoch_data['val_loss_proc'] = results['avg_mse_proc'].item()

            # compute RF score and save checkpoint every 5 epochs
            if epoch % 5 == 0 or epoch == 1:
                # Compute RF score on training dataset
                self.metrics.reset()
                
                with torch.no_grad():
                    for attn_maps, distmats, trees, names, _ , _ in dataloader:
                        attn_maps = attn_maps.to(self.device)
                        distmats = distmats.to(self.device)
                        
                        # forward pass
                        if model.name == "CNN" or model.name == "CNN_Expanded":
                            attn_maps = attn_maps.permute(0, 3, 1, 2)
                            preds = self.model(attn_maps)
                        else:
                            preds = self.model(attn_maps).squeeze(-1)
                        # Symmetrize predictions
                        preds = (preds + preds.transpose(-1, -2)) / 2
                        # Convert from log space to real distances
                        if self.use_log_transform:
                            preds = torch.exp(preds)

                        self.metrics.update(preds.cpu(), distmats.cpu(), trees, names)
                
                results_train = self.metrics.compute()
                print(f"RF Score (train): {results_train['avg_rf_score']:.4f}")
                print(f"MCI Score (train): {results_train['avg_mci_score']:.4f}")
                print(f"KF Score (train): {results_train['avg_kf_score']:.4f}")
                
                epoch_data['rf_score'] = results_train['avg_rf_score'].item()
                epoch_data['loss_proc'] = results_train['avg_mse_proc'].item()
                epoch_data['mci_score'] = results_train['avg_mci_score'].item()
                epoch_data['kf_score'] = results_train['avg_kf_score'].item()
                
                # Compute RF score on validation dataset
                self.metrics.reset()
                
                with torch.no_grad():
                    for attn_maps, distmats, trees, names, _ , _ in dataloader_eval:
                        attn_maps = attn_maps.to(self.device)
                        distmats = distmats.to(self.device)
                        
                        # forward pass
                        if model.name == "CNN" or model.name == "CNN_Expanded":
                            attn_maps = attn_maps.permute(0, 3, 1, 2)
                            preds = self.model(attn_maps)
                        else:
                            preds = self.model(attn_maps).squeeze(-1)
                        # Symmetrize predictions
                        preds = (preds + preds.transpose(-1, -2)) / 2
                        # Convert from log space to real distances
                        if self.use_log_transform:
                            preds = torch.exp(preds)
                        self.metrics.update(preds.cpu(), distmats.cpu(), trees, names)
                
                results_val = self.metrics.compute()
                print(f"RF Score (val): {results_val['avg_rf_score']:.4f}")
                print(f"MCI Score (val): {results_val['avg_mci_score']:.4f}")
                print(f"KF Score (val): {results_val['avg_kf_score']:.4f}")
                epoch_data['val_rf_score'] = results_val['avg_rf_score'].item()
                epoch_data['val_mci_score'] = results_val['avg_mci_score'].item()
                epoch_data['val_kf_score'] = results_val['avg_kf_score'].item()
                
                # Save checkpoint
                if save_dir is not None:
                    checkpoint_path = Path(save_dir) / "checkpoints" / f"checkpoint_epoch_{epoch}.pth"
                    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                    self._save_checkpoint(epoch, self.model, optimizer, checkpoint_path, self.use_log_transform)
                    print(f"Checkpoint saved to {checkpoint_path}")
            
            self.model.train()
            
            training_losses.append(epoch_data)

        # end time
        t_end = time.time()
        print(f"Total training time: {t_end - t0:.2f} seconds")

        if save_dir is not None:
            model_path = Path(save_dir) / "model.pth"
            model_path.parent.mkdir(parents=True, exist_ok=True)
            self._save_checkpoint(
                epoch, 
                self.model, 
                optimizer, 
                model_path,
                self.use_log_transform
            )
            print(f"Final model saved to {model_path}")

            # Save training losses to CSV
            losses_df = pd.DataFrame(training_losses)
            # replace plt with csv in final_path
            csv_path = Path(save_dir) / "training_log.csv"
            losses_df.to_csv(csv_path, index=False)
            print(f"Training losses saved to {csv_path}")

        with torch.no_grad():
            dataloader_eval = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=phylo_collate_fn)
            for attn_maps, distmats, trees, names, _ , _ in dataloader_eval:
                attn_maps = attn_maps.to(self.device)
                # Convert from log space to real distances
                if model.name == "CNN" or model.name == "CNN_Expanded":
                    attn_maps = attn_maps.permute(0, 3, 1, 2)
                    preds = self.model(attn_maps)
                else:
                    preds = self.model(attn_maps).squeeze(-1)
                # Symmetrize predictions
                preds = (preds + preds.transpose(-1, -2)) / 2
                if self.use_log_transform:
                    preds = torch.exp(preds)
                
                self.metrics.update(preds.cpu(), distmats.cpu(), trees, names)
        
        return self.metrics.compute()

    def _save_checkpoint(self, epoch, model, optimizer, path, use_log_transform):
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'use_log_transform': use_log_transform
        }
        torch.save(checkpoint, str(path))

    def _load_checkpoint(self, model, path):
        checkpoint = torch.load(path, map_location=self.device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer = optim.AdamW(model.parameters(), weight_decay=1e-2, lr=self.learning_rate, betas=(0.9, 0.999))
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        epoch = checkpoint['epoch']
        use_log_transform = checkpoint['use_log_transform']
        return model, optimizer, epoch, use_log_transform
    
    # runner/MSATRunner.py

    def _save_results_to_csv(self, results_dict, model_name):
        """Saves evaluation run to a CSV specific to the architecture."""
        # Use architecture name for the filename
        filename = f"eval_{model_name}.csv"
        output_path = Path("results") / "metrics" / filename
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        df = pd.DataFrame([results_dict])
        file_exists = output_path.exists()
        df.to_csv(output_path, mode='a', index=False, header=not file_exists)
        print(f"Architecture-specific metrics logged to {output_path}")

    def evaluate(self, model, dataset, learning_rate, use_log_transform, checkpoint_path=None):
        self.use_log_transform = use_log_transform
        
        dataloader = DataLoader(dataset, batch_size=1, collate_fn=phylo_collate_fn)
        
        if checkpoint_path is not None:
            self.model, _, epochs, use_log_transform = self._load_checkpoint(model, checkpoint_path)
        else:
            self.model = model.to(self.device)
            self.use_log_transform = use_log_transform
            epochs = 0
        
        self.model.eval()
        self.metrics.reset()
        
        # Lists to store individual scores for histogram plotting
        per_sample_scores = defaultdict(dict)
        
        with torch.no_grad():
            for attn_maps, distmats, trees, names, sim_id, iq_tree in dataloader:
                attn_maps = attn_maps.to(self.device)
                
                # Forward pass
                if model.name == "CNN" or model.name == "CNN_Expanded":
                    attn_maps = attn_maps.permute(0, 3, 1, 2)
                    preds = self.model(attn_maps)
                    preds = (preds + preds.transpose(-1, -2)) / 2
                    if self.use_log_transform:
                        preds = torch.exp(preds)
                elif model.name in ("RawAttentionHead", "IQ"):
                    preds = self.model(attn_maps).squeeze(-1)
                    preds = (preds + preds.transpose(-1, -2)) / 2
                else:
                    preds = self.model(attn_maps).squeeze(-1)
                    preds = (preds + preds.transpose(-1, -2)) / 2
                    # Before exp() transform
                    #if model.name == "MLP":
                        #print(f"Raw preds - min: {preds.min():.4f}, max: {preds.max():.4f}, mean: {preds.mean():.4f}")
                        #if preds.mean() < -5:  # Catastrophic sample
                            #print(f"FAILED: sim_id={sim_id[0]}, raw_mean={preds.mean():.4f}")
                            
                    # Compare to target
                    if self.use_log_transform:
                        preds = torch.exp(preds)
                        #if model.name == "MLP":
                            #print(f"Exp preds - min: {preds.min():.4f}, max: {preds.max():.4f}, mean: {preds.mean():.4f}")
                            #print(f"Target - min: {distmats.min():.4f}, max: {distmats.max():.4f}, mean: {distmats.mean():.4f}")
                    

                # Update metrics
                # returns dict with batch (mse_raw, mse_proc, rf_score, mci_score, tree_pred, distmat_proc, distmat_pred)
                results = self.metrics.update(preds.cpu(), distmats.cpu(), trees, names, iq_tree)
               
                sim_key = sim_id[0]
        
                model_name = model.name

                per_sample_scores[model_name][sim_key] = {
                    "mse_raw": results['mse_raw'],
                    "mse_proc": results['mse_proc'],
                    "rf_score": results['rf_score'],
                    "mci_score": results['mci_score'],
                    "kf_score": results['kf_score'],
                    "distmat_pred": results['distmat_pred'],
                    "distmat_proc": results['distmat_proc'], 
                    "tree_pred": results['tree_pred']
                }                   
        
        results = self.metrics.compute()
        
        # Update our per_sample_scores with the RF scores produced by the metric suite
        # (Assuming reconstructed_trees and rf_scores are stored in order)
        # Note: If your metric suite doesn't return per-sample RF, you'd calculate it here
        
        results_dict = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "model_name": model.name,
            "mse_raw": results['avg_mse_raw'].item(),
            "mse_proc": results['avg_mse_proc'].item(),
            "rf_score": results['avg_rf_score'].item(),
            'mci_score': results['avg_mci_score'].item(),
            'kf_score': results['avg_kf_score'].item()
        }

        self._save_results_to_csv(results_dict, model.name)
            
        return results_dict, per_sample_scores