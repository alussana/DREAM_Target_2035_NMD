#!/usr/bin/env python

import pandas as pd
import torch
import pytorch_lightning as pl

import sys

from delvae.model import DELVAE
from delvae.dataloader import create_inference_dataloader


def flatten_predictions(predictions):
    """
    Flatten the predictions from the model.
    Args:
        predictions (list): List of predictions from the model.
    Returns:
        list: Flattened predictions.
    """
    flattened = []
    for batch in predictions:
        for item in batch:
            flattened.append(float(item))
    return flattened


def main():
    # parse command line arguments
    dataset_pt = sys.argv[1]
    model_ckpt = sys.argv[2]

    torch.set_float32_matmul_precision('medium')

    # Load the custom Pytorch dataset (weights_only=False as the source is trusted)  
    dataset = torch.load(dataset_pt, weights_only=False)
    
    # Create DataLoader
    dataloader = create_inference_dataloader(dataset, batch_size=128)
    
    # Load the model
    model = DELVAE.load_from_checkpoint(model_ckpt)

    # Initialize the trainer
    trainer = pl.Trainer(
        accelerator='auto',
    )

    # Perform inference
    predictions = trainer.predict(model, dataloaders=dataloader)

    # Save the predictions
    df = pd.DataFrame(flatten_predictions(predictions))
    print(df.to_csv(sep="\t", index=False))


if __name__ == "__main__":
    main()