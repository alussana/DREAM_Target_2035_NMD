#!/usr/bin/env python

import torch
import pytorch_lightning as pl
from pytorch_lightning.loggers import WandbLogger
import numpy as np
import pandas as pd
import wandb

import sys

from hipredelformer.model import HiPreDELFormer
from hipredelformer.dataloader import create_dataloaders

from sklearn.metrics import precision_score, recall_score, roc_auc_score, balanced_accuracy_score, \
    average_precision_score, roc_curve, precision_score, f1_score, accuracy_score, \
    precision_recall_curve


# custom metrics on early enrichment
# (from https://chemrxiv.org/engage/chemrxiv/article-details/6585ddc19138d23161476eb1)

def plate_ppv(y, y_pred, top_n: int = 128):
    y_pred = np.atleast_1d(y_pred)
    y = np.atleast_1d(y)
    _tmp = np.vstack((y, y_pred)).T[y_pred.argsort()[::-1]][:top_n, :]
    _tmp = _tmp[np.where(_tmp[:, 1] > 0.5)[0]].copy()
    return np.sum(_tmp[:, 0]) / len(_tmp)

def diverse_plate_ppv(y, y_pred, clusters: list, top_n_per_group: int = 15):
    df = pd.DataFrame({"pred": y_pred, "real": y, "CLUSTER_ID": clusters})
    df_groups = df.groupby("CLUSTER_ID")

    _vals = []
    for group, idx in df_groups.groups.items():
        _tmp = df.iloc[idx].copy()
        if sum(df.iloc[idx]["pred"] > 0.5) == 0:
            continue
        _tmp = _tmp[_tmp["pred"] > 0.5].copy()
        _tmp = np.vstack((_tmp["real"].to_numpy(), _tmp["pred"].to_numpy())).T[_tmp["pred"].to_numpy().argsort()[::-1]][:top_n_per_group, :]
        _val = np.sum(_tmp[:, 0]) / len(_tmp)
        _vals.append(_val)

    return np.mean(_vals)


def flatten_predictions(predictions, labels):
    """
    Flatten the predictions from the model and pair with RandomIDs.
    
    Args:
        predictions (list): List of prediction tensors from the model.
        random_ids (list): List of RandomID lists corresponding to each batch.
    
    Returns:
        list: List of dictionaries with 'RandomID' and 'Prediction' for each sample.
    """
    flattened = []
    for batch_preds, batch_labels in zip(predictions, labels):
        for pred, label in zip(batch_preds, batch_labels):
            flattened.append({'preds': float(pred), 'labels': int(label)})
    return flattened


def main():
    # parse command line arguments
    dataset_pt = sys.argv[1]
    val_cluster = int(sys.argv[2])
    max_epochs = int(sys.argv[3])

    torch.set_float32_matmul_precision('medium')

    # initialise the wandb logger and name your wandb project
    wandb_logger = WandbLogger(project='nonsense-mediated-decay', name=f'hipredelformer_cv_{val_cluster}')

    # Load the custom Pytorch dataset (weights_only=False as the source is trusted)  
    dataset = torch.load(dataset_pt, weights_only=False)
    
    # Create DataLoaders with validation cluster = val_cluster
    train_loader, val_loader = create_dataloaders(dataset, val_cluster=val_cluster, batch_size=256)
    
    # Initialize the model
    model = HiPreDELFormer()  

    # Initialize the trainer
    trainer = pl.Trainer(
        max_epochs=max_epochs,
        accelerator='auto',
        logger=wandb_logger,
    )

    # Train the model
    trainer.fit(model, train_loader, val_loader)

    # Get predictions on validation set
    model.eval()
    y_test = []
    preds = []
    raw_predictions = trainer.predict(model, dataloaders=val_loader)
    predictions = [batch_pred['probabilities'] for batch_pred in raw_predictions]
    
    # Extract labels from dataloader batches
    labels = []
    for batch in val_loader:
        labels.append(batch['label'])

    # Flatten predictions and labels
    flattened_predictions = flatten_predictions(predictions, labels)
    for item in flattened_predictions:
        preds.append(item['preds'])
        y_test.append(item['labels'])
    
    # Convert lists to numpy arrays
    y_test = np.array(y_test)
    preds = np.array(preds)
    discrete_preds = (preds > 0.5).astype(int)

    # Compute and log evaluation metrics
    log_dict = {
        "ppv": precision_score(y_test, discrete_preds),
        "recall": recall_score(y_test, discrete_preds),
        "auc_roc": roc_auc_score(y_test, preds),
        "ba": balanced_accuracy_score(y_test, discrete_preds),
        "auc_pr": average_precision_score(y_test, preds),
        "p_ppv": plate_ppv(y_test, preds, top_n=128),
        # "dp_ppv": diverse_plate_ppv(y_test, preds, clusters=clusters[test_idx].tolist()),
    }
    log_dict["val_confusion_matrix"] = wandb.plot.confusion_matrix(
        y_true=y_test,
        preds=discrete_preds,
        class_names=["Negative", "Positive"]
    )
    log_dict["val_roc_curve"] = wandb.plot.roc_curve(
        y_test,
        np.vstack((1-preds, preds)).T, # Use the (N, 2) or (N,) array of probabilities
        labels=["Negative", "Positive"]
    )
    log_dict["val_pr_curve"] = wandb.plot.pr_curve(
        y_test,
        np.vstack((1-preds, preds)).T, # Use the (N, 2) or (N,) array of probabilities
        labels=["Negative", "Positive"]
    )
    wandb_logger.experiment.log(log_dict)

    #wandb.finish()

    # Save the model state_dict
    #torch.save(model.state_dict(), 'delvaeformer_model.pth')

    # Save the model checkpoint
    #trainer.save_checkpoint("models/delvaeformer.ckpt")


if __name__ == "__main__":
    main()