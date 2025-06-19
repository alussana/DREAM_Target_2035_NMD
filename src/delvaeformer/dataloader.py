#!/usr/bin/env python

import torch
from torch.utils.data import DataLoader, Subset

def create_dataloaders(dataset, val_cluster, batch_size=128, num_workers=4, pin_memory=True):
    """
    Create training and validation DataLoaders for the DELVAE.
    
    Args:
        dataset: PyTorch Dataset with attributes ECFP4, ECFP6, FCFP4, FCFP6, MACCS, RDK, AVALON, 
                 ATOMPAIR, TOPTOR, CLUSTER_ID, LABEL
        val_cluster: Cluster ID (0-based) to use for validation
        batch_size: Batch size for DataLoaders
        num_workers: Number of workers for DataLoaders
        pin_memory: Whether to pin memory (recommended for GPU training)
        
    Returns:
        train_loader: DataLoader for training data
        val_loader: DataLoader for validation data
    """
    # Get indices for training and validation based on CLUSTER_ID
    train_indices = []
    val_indices = []
    
    for idx in range(len(dataset)):
        cluster_id = dataset.CLUSTER_ID[idx]
        if cluster_id == val_cluster:
            val_indices.append(idx)
        else:
            train_indices.append(idx)
    
    # Create subsets for training and validation
    train_subset = Subset(dataset, train_indices)
    val_subset = Subset(dataset, val_indices)
    
    # Custom collate function to format batch for DELVAE
    def collate_fn(batch):
        ecfp4_list = []
        ecfp6_list = []
        fcfp4_list = []
        fcfp6_list = []
        toptor_list = []
        maccs_list = []
        rdk_list = []
        avalon_list = []
        atompair_list = []
        mw_list = []
        alogp_list = []
        labels = []
        
        for sample in batch:
            # When using Subset, each sample is already the tuple returned by __getitem__
            ecfp4_list.append(sample[0])    # ECFP4 is at index 0
            ecfp6_list.append(sample[1])    # ECFP6 is at index 1
            fcfp4_list.append(sample[2])    # FCFP4 is at index 2
            fcfp6_list.append(sample[3])    # FCFP6 is at index 3
            toptor_list.append(sample[4])   # TOPTOR is at index 4
            maccs_list.append(sample[5])    # MACCS is at index 5
            rdk_list.append(sample[6])      # RDK is at index 6
            avalon_list.append(sample[7])   # AVALON is at index 7
            atompair_list.append(sample[8]) # ATOMPAIRS is at index 8
            mw_list.append(sample[9])       # MW is at index 9
            alogp_list.append(sample[10])    # ALOGP is at index 10
            labels.append(sample[12])       # LABEL (y) is at index 12 (CLUSTER_ID is at index 11)
            #labels.append(sample[9])        # LABEL (y) is at index 8 (CLUSTER_ID is at index 8)
        
        # Convert lists to tensors
        return {
            'ecfp4': torch.stack(ecfp4_list) if isinstance(ecfp4_list[0], torch.Tensor) else torch.tensor(ecfp4_list),
            'ecfp6': torch.stack(ecfp6_list) if isinstance(ecfp6_list[0], torch.Tensor) else torch.tensor(ecfp6_list),
            'fcfp4': torch.stack(fcfp4_list) if isinstance(fcfp4_list[0], torch.Tensor) else torch.tensor(fcfp4_list),
            'fcfp6': torch.stack(fcfp6_list) if isinstance(fcfp6_list[0], torch.Tensor) else torch.tensor(fcfp6_list),
            'toptor': torch.stack(toptor_list) if isinstance(toptor_list[0], torch.Tensor) else torch.tensor(toptor_list),
            'maccs': torch.stack(maccs_list) if isinstance(maccs_list[0], torch.Tensor) else torch.tensor(maccs_list),
            'rdk': torch.stack(rdk_list) if isinstance(rdk_list[0], torch.Tensor) else torch.tensor(rdk_list),
            'avalon': torch.stack(avalon_list) if isinstance(avalon_list[0], torch.Tensor) else torch.tensor(avalon_list),
            'atompair': torch.stack(atompair_list) if isinstance(atompair_list[0], torch.Tensor) else torch.tensor(atompair_list),
            'mw': torch.stack(mw_list) if isinstance(mw_list[0], torch.Tensor) else torch.tensor(mw_list),
            'alogp': torch.stack(alogp_list) if isinstance(alogp_list[0], torch.Tensor) else torch.tensor(alogp_list),
            'label': torch.stack(labels) if isinstance(labels[0], torch.Tensor) else torch.tensor(labels).view(-1, 1)
        }
    
    # Create DataLoaders
    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collate_fn
    )
    
    val_loader = DataLoader(
        val_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collate_fn
    )
    
    return train_loader, val_loader


def create_strat_dataloaders(dataset, val_fold, batch_size=128, num_workers=4, pin_memory=True):
    """
    Create training and validation DataLoaders for the DELVAE.
    
    Args:
        dataset: PyTorch Dataset with attributes ECFP4, ECFP6, FCFP4, FCFP6, MACCS, RDK, AVALON, 
                 ATOMPAIR, TOPTOR, CLUSTER_ID, LABEL
        val_cluster: Cluster ID (0-based) to use for validation
        batch_size: Batch size for DataLoaders
        num_workers: Number of workers for DataLoaders
        pin_memory: Whether to pin memory (recommended for GPU training)
        
    Returns:
        train_loader: DataLoader for training data
        val_loader: DataLoader for validation data
    """
    # Get indices for training and validation based on CLUSTER_ID
    train_indices = []
    val_indices = []
    
    for idx in range(len(dataset)):
        fold_id = dataset.FOLD_ID[idx]
        if fold_id == val_fold:
            val_indices.append(idx)
        else:
            train_indices.append(idx)
    
    # Create subsets for training and validation
    train_subset = Subset(dataset, train_indices)
    val_subset = Subset(dataset, val_indices)
    
    # Custom collate function to format batch for DELVAE
    def collate_fn(batch):
        ecfp4_list = []
        ecfp6_list = []
        fcfp4_list = []
        fcfp6_list = []
        toptor_list = []
        maccs_list = []
        rdk_list = []
        avalon_list = []
        atompair_list = []
        mw_list = []
        alogp_list = []
        labels = []
        
        for sample in batch:
            # When using Subset, each sample is already the tuple returned by __getitem__
            ecfp4_list.append(sample[0])    # ECFP4 is at index 0
            ecfp6_list.append(sample[1])    # ECFP6 is at index 1
            fcfp4_list.append(sample[2])    # FCFP4 is at index 2
            fcfp6_list.append(sample[3])    # FCFP6 is at index 3
            toptor_list.append(sample[4])   # TOPTOR is at index 4
            maccs_list.append(sample[5])    # MACCS is at index 5
            rdk_list.append(sample[6])      # RDK is at index 6
            avalon_list.append(sample[7])   # AVALON is at index 7
            atompair_list.append(sample[8]) # ATOMPAIRS is at index 8
            mw_list.append(sample[9])       # MW is at index 9
            alogp_list.append(sample[10])    # ALOGP is at index 10
            labels.append(sample[12])       # LABEL (y) is at index 12 (CLUSTER_ID is at index 11)
            #labels.append(sample[9])        # LABEL (y) is at index 8 (CLUSTER_ID is at index 8)
        
        # Convert lists to tensors
        return {
            'ecfp4': torch.stack(ecfp4_list) if isinstance(ecfp4_list[0], torch.Tensor) else torch.tensor(ecfp4_list),
            'ecfp6': torch.stack(ecfp6_list) if isinstance(ecfp6_list[0], torch.Tensor) else torch.tensor(ecfp6_list),
            'fcfp4': torch.stack(fcfp4_list) if isinstance(fcfp4_list[0], torch.Tensor) else torch.tensor(fcfp4_list),
            'fcfp6': torch.stack(fcfp6_list) if isinstance(fcfp6_list[0], torch.Tensor) else torch.tensor(fcfp6_list),
            'toptor': torch.stack(toptor_list) if isinstance(toptor_list[0], torch.Tensor) else torch.tensor(toptor_list),
            'maccs': torch.stack(maccs_list) if isinstance(maccs_list[0], torch.Tensor) else torch.tensor(maccs_list),
            'rdk': torch.stack(rdk_list) if isinstance(rdk_list[0], torch.Tensor) else torch.tensor(rdk_list),
            'avalon': torch.stack(avalon_list) if isinstance(avalon_list[0], torch.Tensor) else torch.tensor(avalon_list),
            'atompair': torch.stack(atompair_list) if isinstance(atompair_list[0], torch.Tensor) else torch.tensor(atompair_list),
            'mw': torch.stack(mw_list) if isinstance(mw_list[0], torch.Tensor) else torch.tensor(mw_list),
            'alogp': torch.stack(alogp_list) if isinstance(alogp_list[0], torch.Tensor) else torch.tensor(alogp_list),
            'label': torch.stack(labels) if isinstance(labels[0], torch.Tensor) else torch.tensor(labels).view(-1, 1)
        }
    
    # Create DataLoaders
    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collate_fn
    )
    
    val_loader = DataLoader(
        val_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collate_fn
    )
    
    return train_loader, val_loader


def create_inference_dataloader(dataset, batch_size=128, num_workers=4, pin_memory=True):
    """
    Create inference DataLoaders for the DELVAE.
    
    Args:
        dataset: PyTorch Dataset with attributes ECFP4, ECFP6, FCFP4, FCFP6, MACCS, RDK, AVALON, 
                 ATOMPAIR, TOPTOR, CLUSTER_ID
        batch_size: Batch size for DataLoaders
        num_workers: Number of workers for DataLoaders
        pin_memory: Whether to pin memory (recommended for GPU training)
        
    Returns:
        train_loader: DataLoader for training data
    """
    
    # Custom collate function to format batch for DELVAE
    def collate_fn(batch):
        random_id_list = []
        ecfp4_list = []
        ecfp6_list = []
        fcfp4_list = []
        fcfp6_list = []
        toptor_list = []
        maccs_list = []
        rdk_list = []
        avalon_list = []
        atompair_list = []
        mw_list = []
        alogp_list = []
        cluster_id_list = []

        for sample in batch:
            # When using Subset, each sample is already the tuple returned by __getitem__
            random_id_list.append(sample[0])    # RandomID is at index 0
            ecfp4_list.append(sample[1])        # ECFP4 is at index 1
            ecfp6_list.append(sample[2])        # ECFP6 is at index 2
            fcfp4_list.append(sample[3])        # FCFP4 is at index 3
            fcfp6_list.append(sample[4])        # FCFP6 is at index 4
            toptor_list.append(sample[5])       # TOPTOR is at index 5
            maccs_list.append(sample[6])        # MACCS is at index 6
            rdk_list.append(sample[7])          # RDK is at index 7
            avalon_list.append(sample[8])       # AVALON is at index 8
            atompair_list.append(sample[9])     # ATOMPAIR is at index 9
            mw_list.append(sample[10])          # MW is at index 10
            alogp_list.append(sample[11])       # ALOGP is at index 11
            cluster_id_list.append(sample[12])  # CLUSTER_ID is at index 12
        
        # Convert lists to tensors
        return {
            'random_id': random_id_list,
            'ecfp4': torch.stack(ecfp4_list) if isinstance(ecfp4_list[0], torch.Tensor) else torch.tensor(ecfp4_list),
            'ecfp6': torch.stack(ecfp6_list) if isinstance(ecfp6_list[0], torch.Tensor) else torch.tensor(ecfp6_list),
            'fcfp4': torch.stack(fcfp4_list) if isinstance(fcfp4_list[0], torch.Tensor) else torch.tensor(fcfp4_list),
            'fcfp6': torch.stack(fcfp6_list) if isinstance(fcfp6_list[0], torch.Tensor) else torch.tensor(fcfp6_list),
            'toptor': torch.stack(toptor_list) if isinstance(toptor_list[0], torch.Tensor) else torch.tensor(toptor_list),
            'maccs': torch.stack(maccs_list) if isinstance(maccs_list[0], torch.Tensor) else torch.tensor(maccs_list),
            'rdk': torch.stack(rdk_list) if isinstance(rdk_list[0], torch.Tensor) else torch.tensor(rdk_list),
            'avalon': torch.stack(avalon_list) if isinstance(avalon_list[0], torch.Tensor) else torch.tensor(avalon_list),
            'atompair': torch.stack(atompair_list) if isinstance(atompair_list[0], torch.Tensor) else torch.tensor(atompair_list),
            'mw': torch.stack(mw_list) if isinstance(mw_list[0], torch.Tensor) else torch.tensor(mw_list),
            'alogp': torch.stack(alogp_list) if isinstance(alogp_list[0], torch.Tensor) else torch.tensor(alogp_list),
            'cluster_id': torch.tensor(cluster_id_list) if isinstance(cluster_id_list[0], int) else torch.stack(cluster_id_list)
        }
    
    # Create DataLoader
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collate_fn
    )

    
    return dataloader


def create_train_dataloader(dataset, batch_size=128, num_workers=4, pin_memory=True):
    """
    Create training and validation DataLoaders for the DELVAE.
    
    Args:
        dataset: PyTorch Dataset with attributes ECFP4, ECFP6, FCFP4, FCFP6, MACCS, RDK, AVALON, 
                 ATOMPAIR, TOPTOR, CLUSTER_ID, LABEL
        batch_size: Batch size for DataLoaders
        num_workers: Number of workers for DataLoaders
        pin_memory: Whether to pin memory (recommended for GPU training)
        
    Returns:
        dataloader: DataLoader for training data
    """
    # Custom collate function to format batch for DELVAE
    def collate_fn(batch):
        ecfp4_list = []
        ecfp6_list = []
        fcfp4_list = []
        fcfp6_list = []
        toptor_list = []
        maccs_list = []
        rdk_list = []
        avalon_list = []
        atompair_list = []
        mw_list = []
        alogp_list = []
        labels = []
        
        for sample in batch:
            # When using Subset, each sample is already the tuple returned by __getitem__
            ecfp4_list.append(sample[0])    # ECFP4 is at index 0
            ecfp6_list.append(sample[1])    # ECFP6 is at index 1
            fcfp4_list.append(sample[2])    # FCFP4 is at index 2
            fcfp6_list.append(sample[3])    # FCFP6 is at index 3
            toptor_list.append(sample[4])   # TOPTOR is at index 4
            maccs_list.append(sample[5])    # MACCS is at index 5
            rdk_list.append(sample[6])      # RDK is at index 6
            avalon_list.append(sample[7])   # AVALON is at index 7
            atompair_list.append(sample[8]) # ATOMPAIRS is at index 8
            mw_list.append(sample[9])       # MW is at index 9
            alogp_list.append(sample[10])    # ALOGP is at index 10
            labels.append(sample[12])       # LABEL (y) is at index 12 (CLUSTER_ID is at index 11)
            #labels.append(sample[9])        # LABEL (y) is at index 8 (CLUSTER_ID is at index 8)
        
        # Convert lists to tensors
        return {
            'ecfp4': torch.stack(ecfp4_list) if isinstance(ecfp4_list[0], torch.Tensor) else torch.tensor(ecfp4_list),
            'ecfp6': torch.stack(ecfp6_list) if isinstance(ecfp6_list[0], torch.Tensor) else torch.tensor(ecfp6_list),
            'fcfp4': torch.stack(fcfp4_list) if isinstance(fcfp4_list[0], torch.Tensor) else torch.tensor(fcfp4_list),
            'fcfp6': torch.stack(fcfp6_list) if isinstance(fcfp6_list[0], torch.Tensor) else torch.tensor(fcfp6_list),
            'toptor': torch.stack(toptor_list) if isinstance(toptor_list[0], torch.Tensor) else torch.tensor(toptor_list),
            'maccs': torch.stack(maccs_list) if isinstance(maccs_list[0], torch.Tensor) else torch.tensor(maccs_list),
            'rdk': torch.stack(rdk_list) if isinstance(rdk_list[0], torch.Tensor) else torch.tensor(rdk_list),
            'avalon': torch.stack(avalon_list) if isinstance(avalon_list[0], torch.Tensor) else torch.tensor(avalon_list),
            'atompair': torch.stack(atompair_list) if isinstance(atompair_list[0], torch.Tensor) else torch.tensor(atompair_list),
            'mw': torch.stack(mw_list) if isinstance(mw_list[0], torch.Tensor) else torch.tensor(mw_list),
            'alogp': torch.stack(alogp_list) if isinstance(alogp_list[0], torch.Tensor) else torch.tensor(alogp_list),
            'label': torch.stack(labels) if isinstance(labels[0], torch.Tensor) else torch.tensor(labels).view(-1, 1)
        }
    
    # Create DataLoaders
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collate_fn
    )
    
    return dataloader
