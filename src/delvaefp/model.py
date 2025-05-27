#!/usr/bin/env python

import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from torch.optim import Adam



def transform_mw(mw):
    """
    Transform molecular weight to a suitable range for training.
    This is a simple linear transformation to scale the values.
    """
    return ( (1 / (1 + torch.exp(-mw))) - 0.5)


def sigmoid_fn(z):
    return 1/(1 + torch.exp(-z))


class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, alpha=0.25):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, input, target):
        bce_loss = F.binary_cross_entropy_with_logits(input, target, reduction='none')
        pt = torch.exp(-bce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * bce_loss
        return focal_loss.mean()


class LargeMolecularVAE(nn.Module):
    def __init__(self, input_dim, latent_dim=512, hidden_dims=[2048, 1024, 512]):
        super().__init__()
        
        # Encoder
        encoder_layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            encoder_layers.append(nn.Linear(prev_dim, hidden_dim))
            encoder_layers.append(nn.ReLU())
            encoder_layers.append(nn.BatchNorm1d(hidden_dim))
            encoder_layers.append(nn.Dropout(0.1))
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
            decoder_layers.append(nn.Dropout(0.1))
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


class DELVAEFP(pl.LightningModule):
    def __init__(self, 
                 latent_dim=512,
                 classifier_dims=[512, 256], 
                 learning_rate=1e-6,
                 beta=1e-2):
        super().__init__()
        self.save_hyperparameters()
        
        # Calculate total input dimension
        # 8 fingerprints of size 2048 + 1 fingerprint (MACCS) of size 167
        self.total_input_dim = 8 * 2048 + 167  # = 16551
        
        # Create single large VAE for all concatenated fingerprints
        self.vae = LargeMolecularVAE(
            input_dim=self.total_input_dim,
            latent_dim=latent_dim,
            hidden_dims=[2048, 1024, 512]
        )
        
        # Classifier network
        classifier_layers = []
        # Latent dimension + mw + alogp
        prev_dim = latent_dim + 2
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
        self.beta = beta  # Beta factor for KL divergence

        # save hyper-parameters to self.hparamsm auto-logged by wandb
        self.save_hyperparameters()
        
    def _concatenate_fingerprints(self, batch):
        """Concatenate all fingerprint types into a single tensor"""
        fingerprint_tensors = []
        
        # Order matters - keep consistent ordering
        fp_order = ['ecfp4', 'ecfp6', 'fcfp4', 'fcfp6', 'toptor', 'rdk', 'avalon', 'atompair', 'maccs']
        
        for fp_type in fp_order:
            fingerprint_tensors.append(batch[fp_type])
        
        # Concatenate along feature dimension
        concatenated_fps = torch.cat(fingerprint_tensors, dim=1)
        return concatenated_fps
        
    def forward(self, batch):
        # transform molecular weight
        batch['mw'] = transform_mw(batch['mw'])
        
        # transform alogp
        batch['alogp'] = sigmoid_fn(batch['alogp'])
        
        # Concatenate all fingerprints
        concatenated_fps = self._concatenate_fingerprints(batch)
        
        # Process through single VAE
        recon, mu, log_var, z = self.vae(concatenated_fps)
        
        # Calculate reconstruction and KL losses
        concatenated_fps_clamped = torch.clamp(concatenated_fps, 0.0, 1.0)
        recon_loss = F.binary_cross_entropy(recon, concatenated_fps_clamped, reduction='mean')
        kl_loss = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp())

        # Concatenate latent representation with mw and alogp
        mw = batch['mw'].view(-1, 1)
        alogp = batch['alogp'].view(-1, 1)
        combined_latent = torch.cat([z, mw, alogp], dim=1)
        
        # Feed to classifier
        prediction = self.classifier(combined_latent)
        
        return prediction, recon_loss, kl_loss
    
    def training_step(self, batch, batch_idx):
        y = batch['label']
        y_hat, recon_loss, kl_loss = self(batch)
        
        # Calculate BCE loss for classification
        bce_loss = F.binary_cross_entropy(y_hat, y.float().view(-1, 1))
        
        # Total loss is a combination of reconstruction, KL, and classification losses
        total_loss = bce_loss + (recon_loss + self.beta * kl_loss) / len(y)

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
        total_loss = bce_loss + (recon_loss + self.beta * kl_loss) / len(y)
        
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
        # Concatenate all fingerprints
        concatenated_fps = self._concatenate_fingerprints(batch)
        
        # Process through VAE to get latent representation
        mu, log_var = self.vae.encode(concatenated_fps)
        z = self.vae.reparameterize(mu, log_var)

        # Concatenate latent representation with mw and alogp
        mw = batch['mw'].view(-1, 1)
        alogp = batch['alogp'].view(-1, 1)
        combined_latent = torch.cat([z, mw, alogp], dim=1)
        
        # Feed to classifier to get predictions
        prediction = self.classifier(combined_latent)
        
        return prediction
    
    def configure_optimizers(self):
        return Adam(self.parameters(), lr=self.learning_rate)