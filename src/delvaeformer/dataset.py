#!/usr/bin/env python3

import torch
from torch.utils.data import Dataset
from sklearn.model_selection import StratifiedKFold
from collections import defaultdict


class DELDataset(Dataset):
    def __init__(
        self, ECFP4, ECFP6, FCFP4, FCFP6, TOPTOR, MACCS, RDK, AVALON, 
        ATOMPAIR, MW, ALOGP, 
        CLUSTER_ID, y
    ):
        """
        Initialize the dataset with input tensors and target tensor.
        Args:
            ECFP4 (torch.Tensor): The ECFP4 input tensor.
            ECFP6 (torch.Tensor): The ECFP6 input tensor.
            FCFP4 (torch.Tensor): The FCFP4 input tensor.
            FCFP6 (torch.Tensor): The FCFP6 input tensor.
            TOPTOR (torch.Tensor): The TOPTOR input tensor.
            MACCS (torch.Tensor): The MACCS input tensor.
            RDK (torch.Tensor): The RDK input tensor.
            AVALON (torch.Tensor): The AVALON input tensor.
            ATOMPAIR(torch.Tensor): The ATOMPAIR input tensor.
            MW (torch.Tensor): The MW input tensor.
            ALOGP (torch.Tensor): The ALOGP input tensor.
            CLUSTER_ID (torch.Tensor): The cluster ID tensor.
            y (torch.Tensor): The target output tensor.
        """
        assert (
            len(ECFP4)
            == len(ECFP6)
            == len(FCFP4)
            == len(FCFP6)
            == len(TOPTOR)
            == len(MACCS)
            == len(RDK)
            == len(AVALON)
            == len(ATOMPAIR)
            == len(MW)
            == len(ALOGP)
            == len(CLUSTER_ID)
            == len(y)
        ), "All tensors must have the same number of examples."
        self.ECFP4 = ECFP4
        self.ECFP6 = ECFP6
        self.FCFP4 = FCFP4
        self.FCFP6 = FCFP6
        self.TOPTOR = TOPTOR
        self.MACCS = MACCS
        self.RDK = RDK
        self.AVALON = AVALON
        self.ATOMPAIR = ATOMPAIR
        self.MW = MW
        self.ALOGP = ALOGP
        self.CLUSTER_ID = CLUSTER_ID
        self.y = y

    def __len__(self):
        # Returns the number of examples in the dataset
        return len(self.y)

    def __getitem__(self, idx):
        # Returns a single example as a tuple (ECFP4, ECFP6, FCFP4, FCFP6, TOPTOR, MACCS, RDK, AVALON, CLUSTER_ID, y)
        return (
            self.ECFP4[idx],
            self.ECFP6[idx],
            self.FCFP4[idx],
            self.FCFP6[idx],
            self.TOPTOR[idx],
            self.MACCS[idx],
            self.RDK[idx],
            self.AVALON[idx],
            self.ATOMPAIR[idx],
            self.MW[idx],
            self.ALOGP[idx],
            self.CLUSTER_ID[idx],
            self.y[idx],
        )
    

class StratDELDataset(DELDataset):
    def __init__(
        self, ECFP4, ECFP6, FCFP4, FCFP6, TOPTOR, MACCS, RDK, AVALON, 
        ATOMPAIR, MW, ALOGP, CLUSTER_ID, y, val_fold=None
    ):
        super().__init__(
            ECFP4, ECFP6, FCFP4, FCFP6, TOPTOR, MACCS, RDK, AVALON,
            ATOMPAIR, MW, ALOGP, CLUSTER_ID, y
        )

        # Compute fold assignments
        self.FOLD_ID = torch.empty_like(self.CLUSTER_ID, dtype=torch.long)
        cluster_ids = self.CLUSTER_ID.numpy()
        labels = self.y.numpy()

        unique_clusters = sorted(set(cluster_ids))
        num_folds = len(unique_clusters)

        # Group indices by cluster
        cluster_to_indices = defaultdict(list)
        for i, cid in enumerate(cluster_ids):
            cluster_to_indices[cid].append(i)

        # For stratified splitting, we consider the cluster as a sample and y values as labels for stratification
        cluster_labels = []
        cluster_representatives = []
        for cid in unique_clusters:
            cluster_labels.append(labels[cluster_to_indices[cid][0]])  # take first sample's label
            cluster_representatives.append(cid)

        skf = StratifiedKFold(n_splits=num_folds, shuffle=True, random_state=42)

        for fold, (_, val_cluster_indices) in enumerate(skf.split(cluster_representatives, cluster_labels)):
            val_cluster_ids = [cluster_representatives[i] for i in val_cluster_indices]
            for cid in val_cluster_ids:
                for idx in cluster_to_indices[cid]:
                    self.FOLD_ID[idx] = fold

        self.val_fold = val_fold  # This can be used externally to filter validation samples

    def __getitem__(self, idx):
        # Include FOLD_ID in the output
        return (
            self.ECFP4[idx],
            self.ECFP6[idx],
            self.FCFP4[idx],
            self.FCFP6[idx],
            self.TOPTOR[idx],
            self.MACCS[idx],
            self.RDK[idx],
            self.AVALON[idx],
            self.ATOMPAIR[idx],
            self.MW[idx],
            self.ALOGP[idx],
            self.CLUSTER_ID[idx],
            self.y[idx],
            self.FOLD_ID[idx],
        )
    

class DELInferenceDataset(Dataset):
    def __init__(
        self, RandomID, ECFP4, ECFP6, FCFP4, FCFP6, TOPTOR, MACCS, RDK, AVALON,
        ATOMPAIR, MW, ALOGP,
        CLUSTER_ID
    ):
        """
        Initialize the dataset with input tensors and target tensor.
        Args:
            RandomID (list): The RandomID input list.
            ECFP4 (torch.Tensor): The ECFP4 input tensor.
            ECFP6 (torch.Tensor): The ECFP6 input tensor.
            FCFP4 (torch.Tensor): The FCFP4 input tensor.
            FCFP6 (torch.Tensor): The FCFP6 input tensor.
            TOPTOR (torch.Tensor): The TOPTOR input tensor.
            MACCS (torch.Tensor): The MACCS input tensor.
            RDK (torch.Tensor): The RDK input tensor.
            AVALON (torch.Tensor): The AVALON input tensor.
            ATOMPAIR(torch.Tensor): The ATOMPAIR input tensor.
            MW (torch.Tensor): The MW input tensor.
            ALOGP (torch.Tensor): The ALOGP input tensor.
            CLUSTER_ID (torch.Tensor): The cluster ID tensor.
        """
        assert (
            len(RandomID)
            == len(ECFP4)
            == len(ECFP6)
            == len(FCFP4)
            == len(FCFP6)
            == len(TOPTOR)
            == len(MACCS)
            == len(RDK)
            == len(AVALON)
            == len(ATOMPAIR)
            == len(MW)
            == len(ALOGP)
            == len(CLUSTER_ID)
        ), "All tensors must have the same number of examples."
        self.RandomID = RandomID
        self.ECFP4 = ECFP4
        self.ECFP6 = ECFP6
        self.FCFP4 = FCFP4
        self.FCFP6 = FCFP6
        self.TOPTOR = TOPTOR
        self.MACCS = MACCS
        self.RDK = RDK
        self.AVALON = AVALON
        self.ATOMPAIR = ATOMPAIR
        self.MW = MW
        self.ALOGP = ALOGP
        self.CLUSTER_ID = CLUSTER_ID

    def __len__(self):
        # Returns the number of examples in the dataset
        return len(self.ECFP4)

    def __getitem__(self, idx):
        # Returns a single example as a tuple (ECFP4, ECFP6, FCFP4, FCFP6, TOPTOR, MACCS, RDK, AVALON, CLUSTER_ID, y)
        return (
            self.RandomID[idx],
            self.ECFP4[idx],
            self.ECFP6[idx],
            self.FCFP4[idx],
            self.FCFP6[idx],
            self.TOPTOR[idx],
            self.MACCS[idx],
            self.RDK[idx],
            self.AVALON[idx],
            self.ATOMPAIR[idx],
            self.MW[idx],
            self.ALOGP[idx],
            self.CLUSTER_ID[idx],
        )
