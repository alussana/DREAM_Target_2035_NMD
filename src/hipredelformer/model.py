#!/usr/bin/env python

import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
import torchmetrics
from typing import Dict, Any, Optional, Tuple
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc
import numpy as np
    

class FocalLoss(nn.Module):
    """Focal Loss for addressing class imbalance"""
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0, reduction: str = 'mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Ensure inputs and targets have compatible shapes
        inputs = inputs.squeeze(-1) if inputs.dim() > 1 and inputs.size(-1) == 1 else inputs
        targets = targets.squeeze(-1) if targets.dim() > 1 and targets.size(-1) == 1 else targets
        
        ce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        p_t = torch.exp(-ce_loss)
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        focal_loss = alpha_t * (1 - p_t) ** self.gamma * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class FingerprintBranch(nn.Module):
    """Individual branch for processing molecular fingerprints"""
    def __init__(self, input_dim: int, hidden_dims: list = [512, 256], dropout: float = 0.3):
        super().__init__()
        
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            prev_dim = hidden_dim
        
        self.network = nn.Sequential(*layers)
        self.output_dim = prev_dim
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class AttentionFusion(nn.Module):
    """Attention mechanism to weight different fingerprint contributions"""
    def __init__(self, feature_dim: int, num_branches: int):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(feature_dim, feature_dim // 4),
            nn.ReLU(),
            nn.Linear(feature_dim // 4, 1)
        )
        self.num_branches = num_branches
    
    def forward(self, branch_outputs: list) -> torch.Tensor:
        # Stack branch outputs: [batch_size, num_branches, feature_dim]
        stacked = torch.stack(branch_outputs, dim=1)
        batch_size, num_branches, feature_dim = stacked.shape
        
        # Compute attention weights for each branch
        attention_scores = self.attention(stacked.view(-1, feature_dim))  # [batch_size * num_branches, 1]
        attention_scores = attention_scores.view(batch_size, num_branches, 1)  # [batch_size, num_branches, 1]
        attention_weights = F.softmax(attention_scores, dim=1)
        
        # Apply attention weights
        weighted_features = (stacked * attention_weights).sum(dim=1)  # [batch_size, feature_dim]
        
        return weighted_features


class HiPreDELFormer(pl.LightningModule):
    """
    PyTorch Lightning model optimized for high precision at low recall
    on imbalanced molecular classification tasks.
    """
    
    def __init__(
        self,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        focal_alpha: float = 0.1,  # Lower alpha for imbalanced data (more weight to minority class)
        focal_gamma: float = 2.0,
        dropout: float = 0.3,
        hidden_dims: list = [512, 256],
        use_molecular_props: bool = True,
        binarize_fingerprints: bool = True,
        precision_threshold: float = 0.8,  # High threshold for precision-focused inference
        max_epochs: int = 100,
        total_steps: Optional[int] = None,
    ):
        super().__init__()
        self.save_hyperparameters()
        
        # Fingerprint dimensions
        self.fp_dims = {
            'ecfp4': 2048, 'ecfp6': 2048, 'fcfp4': 2048, 'fcfp6': 2048,
            'toptor': 2048, 'rdk': 2048, 'avalon': 2048, 'atompair': 2048,
            'maccs': 167
        }
        
        # Create individual branches for each fingerprint type
        self.branches = nn.ModuleDict()
        branch_output_dim = None
        
        for fp_name, dim in self.fp_dims.items():
            branch = FingerprintBranch(dim, hidden_dims, dropout)
            self.branches[fp_name] = branch
            if branch_output_dim is None:
                branch_output_dim = branch.output_dim
        
        # Attention fusion mechanism
        self.attention_fusion = AttentionFusion(branch_output_dim, len(self.fp_dims))
        
        # Molecular properties branch (optional)
        if use_molecular_props:
            self.mol_props_branch = nn.Sequential(
                nn.Linear(2, 32),  # MW and ALogP
                nn.ReLU(),
                nn.Dropout(dropout // 2)
            )
            final_input_dim = branch_output_dim + 32
        else:
            self.mol_props_branch = None
            final_input_dim = branch_output_dim
        
        # Final classification layers
        self.classifier = nn.Sequential(
            nn.Linear(final_input_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout // 2),
            nn.Linear(128, 1)
        )
        
        # Loss function
        self.focal_loss = FocalLoss(alpha=focal_alpha, gamma=focal_gamma)
        
        # Metrics
        self.train_precision = torchmetrics.Precision(task="binary")
        self.train_recall = torchmetrics.Recall(task="binary")
        self.train_f1 = torchmetrics.F1Score(task="binary")
        self.train_auroc = torchmetrics.AUROC(task="binary")
        
        self.val_precision = torchmetrics.Precision(task="binary")
        self.val_recall = torchmetrics.Recall(task="binary")
        self.val_f1 = torchmetrics.F1Score(task="binary")
        self.val_auroc = torchmetrics.AUROC(task="binary")
        
        # For precision at different thresholds
        self.precision_at_thresholds = torchmetrics.PrecisionRecallCurve(task="binary")

        # Metrics storage
        self.training_step_outputs = []
        self.validation_step_outputs = []
        
    def _binarize_fingerprints(self, fingerprints: torch.Tensor) -> torch.Tensor:
        """Convert count-based fingerprints to binary"""
        return (fingerprints > 0).float()
    
    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        # Process each fingerprint type through its branch
        branch_outputs = []
        
        for fp_name in self.fp_dims.keys():
            fp_data = batch[fp_name].float()
            
            # Optionally binarize fingerprints
            if self.hparams.binarize_fingerprints and fp_name != 'maccs':
                fp_data = self._binarize_fingerprints(fp_data)
            
            branch_output = self.branches[fp_name](fp_data)
            branch_outputs.append(branch_output)
        
        # Fuse branch outputs using attention
        fused_features = self.attention_fusion(branch_outputs)
        
        # Add molecular properties if enabled
        if self.mol_props_branch is not None:
            mw = batch['mw'].float().unsqueeze(1)
            alogp = batch['alogp'].float().unsqueeze(1)
            mol_props = torch.cat([mw, alogp], dim=1)
            mol_props_features = self.mol_props_branch(mol_props)
            final_features = torch.cat([fused_features, mol_props_features], dim=1)
        else:
            final_features = fused_features
        
        # Final classification
        logits = self.classifier(final_features)
        return logits
    
    def training_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        logits = self(batch)
        labels = batch['label'].float()
        
        # Focal loss for handling imbalance
        loss = self.focal_loss(logits, labels)
        
        # Calculate metrics - squeeze logits to match label shape
        logits_squeezed = logits.squeeze(-1)
        probs = torch.sigmoid(logits_squeezed)
        preds = (probs > 0.5).float()
        
        self.train_precision(preds, labels.int())
        self.train_recall(preds, labels.int())
        self.train_f1(preds, labels.int())
        self.train_auroc(probs, labels.int())
        
        # Logging
        self.log('train_loss', loss, on_step=True, prog_bar=True)
        self.log('train_precision', self.train_precision, prog_bar=True)
        self.log('train_recall', self.train_recall)
        self.log('train_f1', self.train_f1)
        self.log('train_roc_auc', self.train_auroc, prog_bar=True)

        self.training_step_outputs.append({
            'loss': loss.detach(),
            'probs': probs.detach().cpu(),
            'targets': labels.detach().cpu()
        })
        
        return loss
    
    def validation_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        logits = self(batch)
        labels = batch['label'].float()
        
        loss = self.focal_loss(logits, labels)
        
        # Calculate metrics - squeeze logits to match label shape
        logits_squeezed = logits.squeeze(-1)
        probs = torch.sigmoid(logits_squeezed)
        preds = (probs > 0.5).float()
        
        self.val_precision(preds, labels.int())
        self.val_recall(preds, labels.int())
        self.val_f1(preds, labels.int())
        self.val_auroc(probs, labels.int())
        
        # Store predictions for precision-recall curve
        self.precision_at_thresholds(probs, labels.int())
        
        # Logging
        self.log('val_loss', loss, prog_bar=True)
        self.log('val_precision', self.val_precision, prog_bar=True)
        self.log('val_recall', self.val_recall)
        self.log('val_f1', self.val_f1)
        self.log('val_roc_auc', self.val_auroc, prog_bar=True)

        self.validation_step_outputs.append({
            'loss': loss.detach(),
            'probs': probs.detach().cpu(),
            'targets': labels.detach().cpu()
        })
        
        return loss
    
    def on_train_epoch_end(self):
        if len(self.training_step_outputs) > 0:
            all_probs = torch.cat([x['probs'] for x in self.training_step_outputs])
            all_targets = torch.cat([x['targets'] for x in self.training_step_outputs])
            
            if len(torch.unique(all_targets)) > 1:  # Check if both classes present
                auc_score = roc_auc_score(all_targets.numpy(), all_probs.numpy())
                precision, recall, _ = precision_recall_curve(all_targets.numpy(), all_probs.numpy())
                pr_auc = auc(recall, precision)
                
                self.log('train_roc_auc', auc_score)
                self.log('train_pr_auc', pr_auc)
        
        self.training_step_outputs.clear()
    
    def on_validation_epoch_end(self):
        """Calculate precision at high thresholds for model selection"""
        precision, recall, thresholds = self.precision_at_thresholds.compute()
        
        # Find precision at our target threshold
        threshold_idx = torch.argmin(torch.abs(thresholds - self.hparams.precision_threshold))
        precision_at_threshold = precision[threshold_idx]
        recall_at_threshold = recall[threshold_idx]
        
        self.log('precision_at_high_threshold', precision_at_threshold, prog_bar=True)
        self.log('recall_at_high_threshold', recall_at_threshold)

        if len(self.validation_step_outputs) > 0:
            all_probs = torch.cat([x['probs'] for x in self.validation_step_outputs])
            all_targets = torch.cat([x['targets'] for x in self.validation_step_outputs])
            
            if len(torch.unique(all_targets)) > 1:  # Check if both classes present
                auc_score = roc_auc_score(all_targets.numpy(), all_probs.numpy())
                precision, recall, _ = precision_recall_curve(all_targets.numpy(), all_probs.numpy())
                pr_auc = auc(recall, precision)
                
                self.log('val_roc_auc', auc_score)
                self.log('val_pr_auc', pr_auc)
              
        # Reset the metric
        self.precision_at_thresholds.reset()
        self.validation_step_outputs.clear()
    
    def predict_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> Dict[str, torch.Tensor]:
        """Prediction with high precision threshold"""
        logits = self(batch)
        logits_squeezed = logits.squeeze(-1)
        probs = torch.sigmoid(logits_squeezed)
        
        # Use high threshold for precision-focused predictions
        high_precision_preds = (probs > self.hparams.precision_threshold).float()
        
        return {
            'probabilities': probs,
            'predictions': high_precision_preds,
            'logits': logits_squeezed
        }
    
    def configure_optimizers(self):
        optimizer = AdamW(
            self.parameters(),
            lr=self.hparams.learning_rate,
            weight_decay=self.hparams.weight_decay
        )
        
        # Use OneCycleLR for better convergence
        if self.hparams.total_steps is not None:
            scheduler = OneCycleLR(
                optimizer,
                max_lr=self.hparams.learning_rate,
                total_steps=self.hparams.total_steps,
                pct_start=0.1,
                anneal_strategy='cos'
            )
            return {
                'optimizer': optimizer,
                'lr_scheduler': {
                    'scheduler': scheduler,
                    'interval': 'step'
                }
            }
        else:
            # Fallback to simple step scheduler
            scheduler = torch.optim.lr_scheduler.StepLR(
                optimizer, step_size=30, gamma=0.1
            )
            return {
                'optimizer': optimizer,
                'lr_scheduler': scheduler
            }
    
    def get_high_confidence_predictions(
        self, 
        dataloader, 
        top_k: int = 500,
        diversity_weight: float = 0.1
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Get top-k high confidence predictions with diversity consideration.
        
        Args:
            dataloader: DataLoader for inference
            top_k: Number of top predictions to return
            diversity_weight: Weight for diversity penalty (higher = more diverse)
            
        Returns:
            indices: Indices of selected compounds
            probabilities: Prediction probabilities
            fingerprint_similarities: Pairwise similarities for diversity analysis
        """
        self.eval()
        all_probs = []
        all_indices = []
        all_fingerprints = []
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(dataloader):
                # Move batch to device
                for key in batch:
                    if isinstance(batch[key], torch.Tensor):
                        batch[key] = batch[key].to(self.device)
                
                # Get predictions
                predictions = self.predict_step(batch, batch_idx)
                probs = predictions['probabilities'].cpu()
                
                # Store results
                all_probs.append(probs)
                batch_size = probs.shape[0]
                batch_indices = torch.arange(batch_idx * dataloader.batch_size, 
                                           batch_idx * dataloader.batch_size + batch_size)
                all_indices.append(batch_indices)
                
                # Store concatenated fingerprints for diversity calculation
                fp_concat = torch.cat([
                    batch['ecfp4'].cpu(), batch['ecfp6'].cpu(), 
                    batch['fcfp4'].cpu(), batch['fcfp6'].cpu()
                ], dim=1)
                all_fingerprints.append(fp_concat)
        
        # Concatenate all results
        all_probs = torch.cat(all_probs, dim=0).squeeze()
        all_indices = torch.cat(all_indices, dim=0)
        all_fingerprints = torch.cat(all_fingerprints, dim=0)
        
        # Simple top-k selection (can be enhanced with diversity)
        top_k_values, top_k_indices = torch.topk(all_probs, min(top_k, len(all_probs)))
        selected_indices = all_indices[top_k_indices]
        selected_probs = top_k_values
        selected_fps = all_fingerprints[top_k_indices]
        
        return selected_indices, selected_probs, selected_fps


# Usage example and training setup
def create_model_and_trainer(
    total_steps: int = None,
    gpus: int = 1,
    max_epochs: int = 100,
    **model_kwargs
) -> Tuple[HiPreDELFormer, pl.Trainer]:
    """
    Create model and trainer with optimal settings for high precision classification.
    """
    
    # Model with optimized hyperparameters for precision
    model = HiPreDELFormer(
        learning_rate=1e-3,
        weight_decay=1e-4,
        focal_alpha=0.1,  # Favor minority class
        focal_gamma=2.0,
        dropout=0.3,
        hidden_dims=[512, 256],
        use_molecular_props=True,
        binarize_fingerprints=True,
        precision_threshold=0.8,
        max_epochs=max_epochs,
        total_steps=total_steps,
        **model_kwargs
    )
    
    # Trainer configuration
    trainer = pl.Trainer(
        max_epochs=max_epochs,
        devices=gpus,
        accelerator='gpu' if gpus > 0 else 'cpu',
        precision='16-mixed',  # Mixed precision for faster training
        gradient_clip_val=1.0,  # Gradient clipping for stability
        accumulate_grad_batches=1,
        log_every_n_steps=50,
        check_val_every_n_epoch=1,
        callbacks=[
            pl.callbacks.EarlyStopping(
                monitor='precision_at_high_threshold',
                mode='max',
                patience=15,
                verbose=True
            ),
            pl.callbacks.ModelCheckpoint(
                monitor='precision_at_high_threshold',
                mode='max',
                save_top_k=3,
                filename='best-{epoch}-{precision_at_high_threshold:.3f}'
            ),
            pl.callbacks.LearningRateMonitor(logging_interval='step')
        ]
    )
    
    return model, trainer


# Example training script
if __name__ == "__main__":
    # This would be your actual usage
    from dataloader import create_dataloaders, create_inference_dataloader
    
    # Assuming you have your dataset
    # dataset = YourMolecularDataset(...)
    # train_loader, val_loader = create_dataloaders(dataset, val_cluster=0, batch_size=64)
    
    # Calculate total steps for OneCycleLR
    # total_steps = len(train_loader) * max_epochs
    
    # Create model and trainer
    # model, trainer = create_model_and_trainer(
    #     total_steps=total_steps,
    #     gpus=1,
    #     max_epochs=100
    # )
    
    # Train the model
    # trainer.fit(model, train_loader, val_loader)
    
    # For inference on new data
    # inference_loader = create_inference_dataloader(new_dataset, batch_size=128)
    # indices, probs, fps = model.get_high_confidence_predictions(
    #     inference_loader, 
    #     top_k=500
    # )
    