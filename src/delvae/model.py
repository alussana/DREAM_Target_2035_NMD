#!/usr/bin/env python

import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from torch.optim import Adam

from sklearn.metrics import precision_score, recall_score, roc_auc_score, balanced_accuracy_score, \
    average_precision_score, roc_curve, precision_score, f1_score, accuracy_score, \
    precision_recall_curve


class MolecularVAE(nn.Module):
    def __init__(self, input_dim=2048, latent_dim=128, hidden_dims=[1024, 512, 256]):
        super().__init__()
        
        # Encoder
        encoder_layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            encoder_layers.append(nn.Linear(prev_dim, hidden_dim))
            encoder_layers.append(nn.ReLU())
            encoder_layers.append(nn.BatchNorm1d(hidden_dim))
            prev_dim = hidden_dim
        
        self.encoder = nn.Sequential(*encoder_layers)
        self.fc_mu = nn.Linear(hidden_dims[-1], latent_dim)
        self.fc_var = nn.Linear(hidden_dims[-1], latent_dim)
        
        # Decoder
        decoder_layers = []
        prev_dim = latent_dim
        for hidden_dim in reversed(hidden_dims):
            decoder_layers.append(nn.Linear(prev_dim, hidden_dim))
            decoder_layers.append(nn.ReLU())
            decoder_layers.append(nn.BatchNorm1d(hidden_dim))
            prev_dim = hidden_dim
        
        decoder_layers.append(nn.Linear(hidden_dims[0], input_dim))
        decoder_layers.append(nn.Sigmoid())  # For binary fingerprints
        
        self.decoder = nn.Sequential(*decoder_layers)
    
    def encode(self, x):
        x = self.encoder(x)
        mu = self.fc_mu(x)
        log_var = self.fc_var(x)
        return mu, log_var
    
    def reparameterize(self, mu, log_var):
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        z = mu + eps * std
        return z
    
    def decode(self, z):
        return self.decoder(z)
    
    def forward(self, x):
        mu, log_var = self.encode(x)
        z = self.reparameterize(mu, log_var)
        x_recon = self.decode(z) 
        return x_recon, mu, log_var, z


class DELVAE(pl.LightningModule):
    def __init__(self, 
                 classifier_dims=[512, 256], learning_rate=1e-4):
        super().__init__()
        self.save_hyperparameters()
        
        # Create 9 different VAEs for the 9 different fingerprint types
        self.vaes = nn.ModuleDict({
            'ecfp4': MolecularVAE(2048, 128, [1024, 512, 256]),
            'ecfp6': MolecularVAE(2048, 128, [1024, 512, 256]),
            'fcfp4': MolecularVAE(2048, 128, [1024, 512, 256]),
            'fcfp6': MolecularVAE(2048, 128, [1024, 512, 256]),
            'toptor': MolecularVAE(2048, 128, [1024, 512, 256]),
            'maccs': MolecularVAE(167, 16, [64, 32]),
            'rdk': MolecularVAE(2048, 128, [1024, 512, 256]),
            'avalon': MolecularVAE(2048, 128, [1024, 512, 256]),
            'atompair': MolecularVAE(2048, 128, [1024, 512, 256]),
        })
        
        # Classifier network
        classifier_layers = []
        prev_dim = 8 * 128 + 16 + 2 # Concatenated latent representations + mw + alogp
        for hidden_dim in classifier_dims:
            classifier_layers.append(nn.Linear(prev_dim, hidden_dim))
            classifier_layers.append(nn.ReLU())
            classifier_layers.append(nn.BatchNorm1d(hidden_dim))
            classifier_layers.append(nn.Dropout(0.2))
            prev_dim = hidden_dim
        
        classifier_layers.append(nn.Linear(classifier_dims[-1], 1))
        classifier_layers.append(nn.Sigmoid())
        
        self.classifier = nn.Sequential(*classifier_layers)
        self.learning_rate = learning_rate

        # save hyper-parameters to self.hparamsm auto-logged by wandb
        self.save_hyperparameters()
        
    def forward(self, batch):
        # Process inputs through respective VAEs
        latent_vectors = []
        recon_loss = 0
        kl_loss = 0
        
        for fp_type, vae in self.vaes.items():
            x = batch[fp_type]
            recon, mu, log_var, z = vae(x)
            
            # Add to losses
            x_clamped = torch.clamp(x, 0.0, 1.0) # TMP: clamping to [0, 1] since input fingerprints are not binarized
            recon_loss += F.binary_cross_entropy(recon, x_clamped, reduction='mean') 
            kl_loss += -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp())

            # Store latent vector
            latent_vectors.append(z)

        # Concatenate all latent representations with mw and alogp
        mw = batch['mw'].view(-1, 1)
        alogp = batch['alogp'].view(-1, 1)
        combined_latent = torch.cat(latent_vectors + [mw, alogp], dim=1)
        
        # Feed to classifier
        prediction = self.classifier(combined_latent)
        
        return prediction, recon_loss, kl_loss
    
    def training_step(self, batch, batch_idx):
        y = batch['label']
        y_hat, recon_loss, kl_loss = self(batch)
        
        # Calculate BCE loss for classification
        bce_loss = F.binary_cross_entropy(y_hat, y.float().view(-1, 1))
        
        # Total loss is a combination of reconstruction, KL, and classification losses
        # You may want to use weighting factors to balance these
        beta = 0.1  # Beta factor for KL divergence (adjust as needed)
        total_loss = bce_loss + (recon_loss + beta * kl_loss) / len(y)

        # Calculate metrics 
        preds = (y_hat > 0.5).float()
        acc = (preds == y.float().view(-1, 1)).float().mean()

        self.log('train_loss', total_loss)
        self.log('train_acc', acc)
        self.log('train_bce', bce_loss)
        self.log('train_recon', recon_loss / len(y))
        self.log('train_kl', kl_loss / len(y))
        
        return total_loss
    
    def validation_step(self, batch, batch_idx):
        y = batch['label']
        y_hat, recon_loss, kl_loss = self(batch)
        
        bce_loss = F.binary_cross_entropy(y_hat, y.float().view(-1, 1))
        beta = 0.1
        total_loss = bce_loss + (recon_loss + beta * kl_loss) / len(y)
        
        # Calculate metrics
        preds = (y_hat > 0.5).float()
        acc = (preds == y.float().view(-1, 1)).float().mean()
        
        self.log('val_loss', total_loss)
        self.log('val_acc', acc)
        self.log('val_bce', bce_loss)
        self.log('val_recon', recon_loss / len(y))
        self.log('val_kl', kl_loss / len(y))
        
        return total_loss
    
    def test_step(self, batch, batch_idx):
        y = batch['label']
        y_hat, recon_loss, kl_loss = self(batch)
        
        bce_loss = F.binary_cross_entropy(y_hat, y.float().view(-1, 1))
        
        # Calculate metrics
        preds = (y_hat > 0.5).float()
        acc = (preds == y.float().view(-1, 1)).float().mean()
        
        self.log('test_loss', bce_loss)
        self.log('test_acc', acc)
        self.log('test_bce', bce_loss)
        self.log('test_recon', recon_loss / len(y))
        self.log('test_kl', kl_loss / len(y))
        
        return bce_loss
    
    def predict_step(self, batch, batch_idx):
        # Process inputs through respective VAEs
        latent_vectors = []
        
        for fp_type, vae in self.vaes.items():
            x = batch[fp_type]
            # We only need the latent vectors for prediction
            mu, log_var = vae.encode(x)
            z = vae.reparameterize(mu, log_var)
            
            # Store latent vector
            latent_vectors.append(z)

        # Concatenate all latent representations with mw and alogp
        mw = batch['mw'].view(-1, 1)
        alogp = batch['alogp'].view(-1, 1)
        combined_latent = torch.cat(latent_vectors + [mw, alogp], dim=1)
        
        # Feed to classifier to get predictions
        prediction = self.classifier(combined_latent)
        
        return prediction
    
    def configure_optimizers(self):
        return Adam(self.parameters(), lr=self.learning_rate)