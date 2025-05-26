#!/usr/bin/env python

import torch
import pytorch_lightning as pl
from pytorch_lightning.loggers import WandbLogger
import wandb

import sys

from delformer.model import DELFORMER
from delformer.dataloader import create_dataloaders


def main():
    # parse command line arguments
    dataset_pt = sys.argv[1]
    val_cluster = int(sys.argv[2])
    max_epochs = int(sys.argv[3])

    torch.set_float32_matmul_precision('medium')

    # initialise the wandb logger and name your wandb project
    wandb_logger = WandbLogger(project='nonsense-mediated-decay', name=f'delformer_cv_{val_cluster}')

    # Load the custom Pytorch dataset (weights_only=False as the source is trusted)  
    dataset = torch.load(dataset_pt, weights_only=False)
    
    # Create DataLoaders with validation cluster = val_cluster
    train_loader, val_loader = create_dataloaders(dataset, val_cluster=val_cluster, batch_size=128)
    
    # Initialize the model
    model = DELFORMER(
        classifier_dims=[512, 256],
        learning_rate=1e-5
    )  

    # Initialize the trainer
    trainer = pl.Trainer(
        max_epochs=max_epochs,
        accelerator='auto',
        logger=wandb_logger,
    )

    # Train the model
    trainer.fit(model, train_loader, val_loader)

    wandb.finish()

    # Save the model state_dict
    #torch.save(model.state_dict(), 'delformer_model.pth')

    # Save the model checkpoint
    #trainer.save_checkpoint("models/delformer.ckpt")


if __name__ == "__main__":
    main()