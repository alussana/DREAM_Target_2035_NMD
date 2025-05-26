#!/usr/bin/env python

import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from torch.optim import Adam
import math


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=20000):
        super().__init__()
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:x.size(0), :]


class MolecularTransformerEncoder(nn.Module):
    def __init__(self, input_dim, d_model=512, nhead=8, num_layers=6, dim_feedforward=2048, dropout=0.1):
        super().__init__()
        
        # Project input features to model dimension
        self.input_projection = nn.Linear(input_dim, d_model)
        
        # Positional encoding (optional for molecular features, but can help)
        self.pos_encoder = PositionalEncoding(d_model)
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Layer normalization
        self.layer_norm = nn.LayerNorm(d_model)
        
    def forward(self, x):
        # x shape: (batch_size, sequence_length, input_dim)
        x = self.input_projection(x)  # (batch_size, seq_len, d_model)
        
        # Apply positional encoding (transpose for positional encoding, then back)
        x = x.transpose(0, 1)  # (seq_len, batch_size, d_model)
        x = self.pos_encoder(x)
        x = x.transpose(0, 1)  # (batch_size, seq_len, d_model)
        
        # Apply transformer encoder
        x = self.transformer_encoder(x)  # (batch_size, seq_len, d_model)
        
        # Apply layer normalization
        x = self.layer_norm(x)
        
        return x


class DELFORMER(pl.LightningModule):
    def __init__(self, 
                 d_model=512,
                 nhead=8,
                 num_layers=6,
                 dim_feedforward=2048,
                 dropout=0.1,
                 chunk_size=256,
                 classifier_dims=[512, 256],
                 learning_rate=1e-4):
        super().__init__()
        self.save_hyperparameters()
        
        # Calculate total input dimension
        # 8 fingerprints of size 2048 + 1 fingerprint (MACCS) of size 167 + mw + alogp
        self.total_input_dim = 8 * 2048 + 167 + 2  # = 16553
        self.chunk_size = chunk_size
        self.d_model = d_model
        
        # Calculate number of chunks
        self.num_chunks = (self.total_input_dim + chunk_size - 1) // chunk_size
        
        # Transformer encoder
        self.transformer = MolecularTransformerEncoder(
            input_dim=chunk_size,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout
        )
        
        # Global pooling strategies
        self.pooling_type = 'attention'  # Options: 'mean', 'max', 'cls', 'attention'
        
        if self.pooling_type == 'cls':
            # Add a learnable CLS token
            self.cls_token = nn.Parameter(torch.randn(1, 1, chunk_size))
        elif self.pooling_type == 'attention':
            # Attention pooling
            self.attention_pool = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
            self.attention_query = nn.Parameter(torch.randn(1, 1, d_model))
        
        # Classifier network
        classifier_layers = []
        prev_dim = d_model
        for hidden_dim in classifier_dims:
            classifier_layers.append(nn.Linear(prev_dim, hidden_dim))
            classifier_layers.append(nn.GELU())
            classifier_layers.append(nn.LayerNorm(hidden_dim))
            classifier_layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim
        
        classifier_layers.append(nn.Linear(classifier_dims[-1], 1))
        classifier_layers.append(nn.Sigmoid())
        
        self.classifier = nn.Sequential(*classifier_layers)
        self.learning_rate = learning_rate

        # save hyper-parameters to self.hparams, auto-logged by wandb
        self.save_hyperparameters()
        
    def _concatenate_all_features(self, batch):
        """Concatenate all fingerprint types, mw, and alogp into a single tensor"""
        feature_tensors = []
        
        # Order matters - keep consistent ordering
        fp_order = ['ecfp4', 'ecfp6', 'fcfp4', 'fcfp6', 'toptor', 'rdk', 'avalon', 'atompair', 'maccs']
        
        for fp_type in fp_order:
            feature_tensors.append(batch[fp_type])
        
        # Add molecular properties
        mw = batch['mw'].view(-1, 1)
        alogp = batch['alogp'].view(-1, 1)
        feature_tensors.extend([mw, alogp])
        
        # Concatenate along feature dimension
        concatenated_features = torch.cat(feature_tensors, dim=1)
        return concatenated_features
    
    def _chunk_features(self, features):
        """Convert concatenated features into chunks for sequence processing"""
        batch_size = features.size(0)
        
        # Pad features to make them divisible by chunk_size
        padded_length = self.num_chunks * self.chunk_size
        if features.size(1) < padded_length:
            padding = torch.zeros(batch_size, padded_length - features.size(1), device=features.device)
            features = torch.cat([features, padding], dim=1)
        
        # Reshape into chunks: (batch_size, num_chunks, chunk_size)
        chunked_features = features.view(batch_size, self.num_chunks, self.chunk_size)
        
        return chunked_features
    
    def _global_pool(self, transformer_output):
        """Apply global pooling to transformer output"""
        if self.pooling_type == 'mean':
            return torch.mean(transformer_output, dim=1)
        elif self.pooling_type == 'max':
            return torch.max(transformer_output, dim=1)[0]
        elif self.pooling_type == 'cls':
            # Return the CLS token representation (first token)
            return transformer_output[:, 0, :]
        elif self.pooling_type == 'attention':
            # Attention pooling
            batch_size = transformer_output.size(0)
            query = self.attention_query.expand(batch_size, -1, -1)
            pooled_output, _ = self.attention_pool(query, transformer_output, transformer_output)
            return pooled_output.squeeze(1)
        else:
            raise ValueError(f"Unknown pooling type: {self.pooling_type}")
        
    def forward(self, batch):
        # Concatenate all features
        concatenated_features = self._concatenate_all_features(batch)
        
        # Convert to chunks for sequence processing
        chunked_features = self._chunk_features(concatenated_features)
        
        # Add CLS token if using CLS pooling
        if self.pooling_type == 'cls':
            batch_size = chunked_features.size(0)
            cls_tokens = self.cls_token.expand(batch_size, -1, -1)
            chunked_features = torch.cat([cls_tokens, chunked_features], dim=1)
        
        # Process through transformer
        transformer_output = self.transformer(chunked_features)
        
        # Global pooling to get fixed-size representation
        pooled_output = self._global_pool(transformer_output)
        
        # Feed to classifier
        prediction = self.classifier(pooled_output)
        
        return prediction
    
    def training_step(self, batch, batch_idx):
        y = batch['label']
        y_hat = self(batch)
        
        # Calculate BCE loss for classification
        bce_loss = F.binary_cross_entropy(y_hat, y.float().view(-1, 1))

        # Calculate metrics 
        preds = (y_hat > 0.5).float()
        acc = (preds == y.float().view(-1, 1)).float().mean()

        self.log('train_loss', bce_loss)
        self.log('train_acc', acc)
        
        return bce_loss
    
    def validation_step(self, batch, batch_idx):
        y = batch['label']
        y_hat = self(batch)
        
        bce_loss = F.binary_cross_entropy(y_hat, y.float().view(-1, 1))
        
        # Calculate metrics
        preds = (y_hat > 0.5).float()
        acc = (preds == y.float().view(-1, 1)).float().mean()
        
        self.log('val_loss', bce_loss)
        self.log('val_acc', acc)
        
        return bce_loss
    
    def test_step(self, batch, batch_idx):
        y = batch['label']
        y_hat = self(batch)
        
        bce_loss = F.binary_cross_entropy(y_hat, y.float().view(-1, 1))
        
        # Calculate metrics
        preds = (y_hat > 0.5).float()
        acc = (preds == y.float().view(-1, 1)).float().mean()
        
        self.log('test_loss', bce_loss)
        self.log('test_acc', acc)
        
        return bce_loss
    
    def predict_step(self, batch, batch_idx):
        # Get predictions
        prediction = self(batch)
        return prediction
    
    def configure_optimizers(self):
        # Use AdamW with weight decay for transformer models
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.learning_rate, weight_decay=0.01)
        
        # Use a simple step-based scheduler to avoid validation dependency issues
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=1000, gamma=0.9
        )
        
        return {
            'optimizer': optimizer,
            'lr_scheduler': {
                'scheduler': scheduler,
                'interval': 'step',
                'frequency': 1
            }
        }