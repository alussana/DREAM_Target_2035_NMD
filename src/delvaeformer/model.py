#!/usr/bin/env python

import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
import torchmetrics
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc
import numpy as np


class FingerprintEncoder(nn.Module):
    """Encoder for molecular fingerprints with optional binarization"""
    
    def __init__(self, input_dim, hidden_dim, output_dim, dropout=0.3, binarize=True):
        super().__init__()
        self.binarize = binarize
        
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, output_dim)
        )
    
    def forward(self, x):
        if self.binarize:
            x = (x > 0).float()
        return self.encoder(x)


class PropertyEncoder(nn.Module):
    """Encoder for molecular properties (MW, ALogP)"""
    
    def __init__(self, input_dim, output_dim, dropout=0.2):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, output_dim)
        )
    
    def forward(self, x):
        return self.encoder(x)


class DELVAEFormer(pl.LightningModule):
    """
    Deep Ensemble Learning for Variational Autoencoder Enhanced binary classification
    Handles imbalanced molecular classification with multiple fingerprint types
    """
    
    def __init__(
        self,
        learning_rate=3e-3,
        weight_decay=1e-4,
        pos_weight=10.0, 
        dropout=0.3,
        fingerprint_hidden_dim=512,
        fingerprint_output_dim=128,
        use_properties=True,
        focal_loss_alpha=0.25,
        focal_loss_gamma=2.0,
        label_smoothing=0.05,
        precision_threshold=0.8,
    ):
        super().__init__()
        self.save_hyperparameters()
        
        # Fingerprint encoders - all 2048 except MACCS (167)
        self.ecfp4_encoder = FingerprintEncoder(2048, fingerprint_hidden_dim, fingerprint_output_dim, dropout)
        self.ecfp6_encoder = FingerprintEncoder(2048, fingerprint_hidden_dim, fingerprint_output_dim, dropout)
        self.fcfp4_encoder = FingerprintEncoder(2048, fingerprint_hidden_dim, fingerprint_output_dim, dropout)
        self.fcfp6_encoder = FingerprintEncoder(2048, fingerprint_hidden_dim, fingerprint_output_dim, dropout)
        self.toptor_encoder = FingerprintEncoder(2048, fingerprint_hidden_dim, fingerprint_output_dim, dropout)
        self.rdk_encoder = FingerprintEncoder(2048, fingerprint_hidden_dim, fingerprint_output_dim, dropout)
        self.avalon_encoder = FingerprintEncoder(2048, fingerprint_hidden_dim, fingerprint_output_dim, dropout)
        self.atompair_encoder = FingerprintEncoder(2048, fingerprint_hidden_dim, fingerprint_output_dim, dropout)
        self.maccs_encoder = FingerprintEncoder(167, fingerprint_hidden_dim//2, fingerprint_output_dim//2, dropout)
        
        # Property encoder (MW, ALogP)
        self.use_properties = use_properties
        if use_properties:
            self.property_encoder = PropertyEncoder(2, 32, dropout)
            # attended_fp (avg of 8 fingerprints) + maccs + properties
            total_features = fingerprint_output_dim + fingerprint_output_dim//2 + 32
        else:
            # attended_fp (avg of 8 fingerprints) + maccs
            total_features = fingerprint_output_dim + fingerprint_output_dim//2
        
        # Attention mechanism for fingerprint fusion
        self.attention = nn.MultiheadAttention(
            embed_dim=fingerprint_output_dim,
            num_heads=8,
            dropout=dropout,
            batch_first=True
        )
        
        # Classification head with residual connections
        self.classifier = nn.Sequential(
            nn.Linear(total_features, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            nn.Linear(256, 1)
        )
        
        # Loss parameters
        self.pos_weight = torch.tensor(pos_weight)
        self.focal_loss_alpha = focal_loss_alpha
        self.focal_loss_gamma = focal_loss_gamma
        self.label_smoothing = label_smoothing

        # For precision at different thresholds
        self.precision_at_thresholds = torchmetrics.PrecisionRecallCurve(task="binary")
        
        # Metrics storage
        self.training_step_outputs = []
        self.validation_step_outputs = []
    
    def focal_loss(self, inputs, targets):
        """Focal loss to handle class imbalance"""
        ce_loss = F.binary_cross_entropy_with_logits(
            inputs, targets, pos_weight=self.pos_weight.to(inputs.device)
        )
        pt = torch.exp(-ce_loss)
        focal_loss = self.focal_loss_alpha * (1-pt)**self.focal_loss_gamma * ce_loss
        return focal_loss.mean()
    
    def label_smooth_loss(self, inputs, targets):
        """Label smoothing to prevent overconfidence"""
        smoothed_targets = targets * (1 - self.label_smoothing) + 0.5 * self.label_smoothing
        return F.binary_cross_entropy_with_logits(inputs, smoothed_targets)
    
    def forward(self, batch):
        # Encode fingerprints
        ecfp4_feat = self.ecfp4_encoder(batch['ecfp4'].float())
        ecfp6_feat = self.ecfp6_encoder(batch['ecfp6'].float())
        fcfp4_feat = self.fcfp4_encoder(batch['fcfp4'].float())
        fcfp6_feat = self.fcfp6_encoder(batch['fcfp6'].float())
        toptor_feat = self.toptor_encoder(batch['toptor'].float())
        rdk_feat = self.rdk_encoder(batch['rdk'].float())
        avalon_feat = self.avalon_encoder(batch['avalon'].float())
        atompair_feat = self.atompair_encoder(batch['atompair'].float())
        maccs_feat = self.maccs_encoder(batch['maccs'].float())
        
        # Stack fingerprint features for attention
        fp_features = torch.stack([
            ecfp4_feat, ecfp6_feat, fcfp4_feat, fcfp6_feat,
            toptor_feat, rdk_feat, avalon_feat, atompair_feat
        ], dim=1)  # [batch_size, 8, fingerprint_output_dim]
        
        # Apply attention to fingerprint features
        attended_fp, _ = self.attention(fp_features, fp_features, fp_features)
        attended_fp = attended_fp.mean(dim=1)  # Average over fingerprint types
        
        # Concatenate all features
        features = [attended_fp, maccs_feat]
        
        if self.use_properties:
            prop_feat = self.property_encoder(torch.stack([batch['mw'], batch['alogp']], dim=1).float())
            features.append(prop_feat)
        
        combined_features = torch.cat(features, dim=1)
        
        # Classification
        logits = self.classifier(combined_features)
        return logits
    
    def training_step(self, batch, batch_idx):
        logits = self(batch).squeeze()
        targets = batch['label'].float().squeeze()
        
        # Combined loss: focal loss + label smoothing
        focal_loss = self.focal_loss(logits, targets)
        smooth_loss = self.label_smooth_loss(logits, targets)
        loss = 0.7 * focal_loss + 0.3 * smooth_loss
        
        # Metrics
        probs = torch.sigmoid(logits)
        preds = (probs > 0.5).float()
        acc = (preds == targets).float().mean()
        
        self.log('train_loss', loss, prog_bar=True)
        self.log('train_acc', acc, prog_bar=True)
        
        self.training_step_outputs.append({
            'loss': loss.detach(),
            'probs': probs.detach().cpu(),
            'targets': targets.detach().cpu()
        })
        
        return loss
    
    def validation_step(self, batch, batch_idx):
        logits = self(batch).squeeze()
        targets = batch['label'].float().squeeze()
        
        # Use standard BCE for validation
        loss = F.binary_cross_entropy_with_logits(logits, targets)
        
        # Metrics
        probs = torch.sigmoid(logits)
        preds = (probs > 0.5).float()
        acc = (preds == targets).float().mean()

        # Store predictions for precision-recall curve
        self.precision_at_thresholds(probs, targets.int())

        self.log('val_loss', loss, prog_bar=True)
        self.log('val_acc', acc, prog_bar=True)
        
        self.validation_step_outputs.append({
            'loss': loss.detach(),
            'probs': probs.detach().cpu(),
            'targets': targets.detach().cpu()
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
        
        self.validation_step_outputs.clear()
    
    def configure_optimizers(self):
        optimizer = AdamW(
            self.parameters(),
            lr=self.hparams.learning_rate,
            weight_decay=self.hparams.weight_decay
        )
        
        scheduler = CosineAnnealingLR(
            optimizer,
            T_max=100,  # Adjust based on your training epochs
            eta_min=1e-6
        )
        
        return {
            'optimizer': optimizer,
            'lr_scheduler': {
                'scheduler': scheduler,
                'monitor': 'val_loss'
            }
        }
    
    def predict_step(self, batch, batch_idx):
        logits = self(batch).squeeze()
        probs = torch.sigmoid(logits)
        return probs


# Example usage and training script
if __name__ == "__main__":
    # Initialize model
    model = DELVAEFormer(
        learning_rate=1e-4,
        pos_weight=10.0, 
        dropout=0.3,
        use_properties=True  # Set to False in order not to use MW and ALogP
    )
    
    # Example of how to use with dataloaders
    from dataloader import create_dataloaders
    
    # Assuming dataset is ready
    # train_loader, val_loader = create_dataloaders(dataset, val_cluster=0)
    
    # trainer = pl.Trainer(
    #     max_epochs=100,
    #     accelerator='gpu' if torch.cuda.is_available() else 'cpu',
    #     devices=1,
    #     precision=16,  # Mixed precision for faster training
    #     gradient_clip_val=1.0,
    #     callbacks=[
    #         pl.callbacks.ModelCheckpoint(
    #             monitor='val_pr_auc',
    #             mode='max',
    #             save_top_k=3
    #         ),
    #         pl.callbacks.EarlyStopping(
    #             monitor='val_pr_auc',
    #             patience=15,
    #             mode='max'
    #         )
    #     ]
    # )
    
    # trainer.fit(model, train_loader, val_loader)
