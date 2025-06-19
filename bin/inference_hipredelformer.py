#!/usr/bin/env python

import pandas as pd
import torch
import pytorch_lightning as pl

import sys

from hipredelformer.model import HiPreDELFormer
from hipredelformer.dataloader import create_inference_dataloader


def flatten_predictions(predictions, random_ids, cluster_ids):
    """
    Flatten the predictions from the model and pair with RandomIDs.
    
    Args:
        predictions (list): List of prediction tensors from the model.
        random_ids (list): List of RandomID lists corresponding to each batch.
    
    Returns:
        list: List of dictionaries with 'RandomID' and 'Prediction' for each sample.
    """
    flattened = []
    for batch_preds, batch_ids, batch_clusts in zip(predictions, random_ids, cluster_ids):
        for pred, rid, clust in zip(batch_preds, batch_ids, batch_clusts):
            flattened.append({'RandomID': rid, 'Prediction': float(pred), 
                             'ClusterID': int(clust)})
    return flattened


def main():
    # parse command line arguments
    dataset_pt = sys.argv[1]
    model_ckpt = sys.argv[2]
    inference_results = sys.argv[3]

    torch.set_float32_matmul_precision('medium')

    # Load the custom Pytorch dataset (weights_only=False as the source is trusted)  
    dataset = torch.load(dataset_pt, weights_only=False)
    
    # Create DataLoader
    dataloader = create_inference_dataloader(dataset, batch_size=256)
    
    # Load the model
    model = HiPreDELFormer.load_from_checkpoint(model_ckpt)

    # Initialize the trainer
    trainer = pl.Trainer(
        accelerator='auto',
    )

    # Perform inference
    raw_predictions = trainer.predict(model, dataloaders=dataloader)
    predictions = [batch_pred['probabilities'] for batch_pred in raw_predictions]

    # Extract RandomIDs from dataloader batches
    random_ids = []
    for batch in dataloader:
        random_ids.append(batch['random_id'])

    # Extract cluster IDs from dataloader batches
    cluster_ids = []
    for batch in dataloader:
        cluster_ids.append(batch['cluster_id'])

    # Flatten the predictions and pair with RandomIDs
    results = flatten_predictions(predictions, random_ids, cluster_ids)

    # Save the predictions with RandomIDs
    df = pd.DataFrame(results)
    df.to_csv(inference_results, sep="\t", index=False)


if __name__ == "__main__":
    main()