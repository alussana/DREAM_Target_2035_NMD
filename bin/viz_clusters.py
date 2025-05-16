#!/usr/bin/env python3

import sys
import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from umap import UMAP
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt


fingerprint_names = [
    "ECFP4",
    "ECFP6",
    "FCFP4",
    "FCFP6",
    "TOPTOR",
    "MACCS",
    "RDK",
    "AVALON",
]


def sample_clusters(mol_fp, cluster_id, label, max_samples_per_cluster=64):
    """
    Randomly sample up to max_samples_per_cluster elements from each cluster.
    
    Parameters:
    -----------
    mol_fp : numpy.ndarray
        Array of molecular fingerprints with shape (n_samples, fingerprint_dim)
    cluster_id : numpy.ndarray
        Array of cluster labels with shape (n_samples,)
    max_samples_per_cluster : int, optional
        Maximum number of samples to select from each cluster (default is 64)
    
    Returns:
    --------
    tuple of numpy.ndarray
        Sampled molecular fingerprints and corresponding cluster labels
    """
    # Ensure inputs are numpy arrays
    mol_fp = np.asarray(mol_fp)
    cluster_id = np.asarray(cluster_id)
    label = np.asarray(label)
    
    # Find unique clusters
    unique_clusters = np.unique(cluster_id)
    
    # Lists to store sampled data
    sampled_mol_fp = []
    sampled_cluster_id = []
    sampled_labels = []
    
    # Sample from each cluster
    for cluster in unique_clusters:
        # Find indices of current cluster
        cluster_indices = np.where(cluster_id == cluster)[0]
        
        # Randomly sample up to max_samples_per_cluster
        if len(cluster_indices) > max_samples_per_cluster:
            sampled_indices = np.random.choice(
                cluster_indices, 
                size=max_samples_per_cluster, 
                replace=False
            )
        else:
            sampled_indices = cluster_indices
        
        # Append sampled data
        sampled_mol_fp.append(mol_fp[sampled_indices])
        sampled_cluster_id.append(cluster_id[sampled_indices])
        sampled_labels.append(label[sampled_indices])
    
    # Concatenate results
    sampled_mol_fp = np.vstack(sampled_mol_fp)
    sampled_cluster_id = np.concatenate(sampled_cluster_id)
    sampled_labels = np.concatenate(sampled_labels)
    
    return sampled_mol_fp, sampled_cluster_id, sampled_labels


def read_parquet_file(file_path, columns=None, nrows=None):
    df = pd.read_parquet(file_path, columns=columns, engine="pyarrow")
    if nrows is not None:
        df = df.head(nrows)
    return df


def process_column_to_array(df, column_name):
    if isinstance(df[column_name].iloc[0], str):
        # Column is string, needs conversion
        return np.stack(
            df[column_name].apply(lambda x: np.fromstring(x, sep=",", dtype=np.float32))
        )
    else:
        # Column is already array-like
        return np.stack(df[column_name])


"""
input_pq = "input/parquet_file.pq"
max_samples_per_cluster = 128
out_prefix = "dataset/train_clustered"
"""

def main():
    # Parse command line arguments
    input_pq = sys.argv[1]
    max_samples_per_cluster = int(sys.argv[2])
    out_prefix = sys.argv[3]

    # load cluster IDs
    cluster_id = read_parquet_file(input_pq, columns=["CLUSTER_ID"])
    cluster_id = process_column_to_array(cluster_id, "CLUSTER_ID")

    # load labels
    label = read_parquet_file(input_pq, columns=["LABEL"])
    label = process_column_to_array(label, "LABEL")

    for fp_col in fingerprint_names:
        # load fingerprints
        df = read_parquet_file(input_pq, columns=[fp_col])
        mol_fp = process_column_to_array(df, fp_col)

        # sample max n elements from each cluster
        sampled_fp, sampled_clusters, sampled_labels = sample_clusters(mol_fp, cluster_id, label, max_samples_per_cluster=max_samples_per_cluster)

        # take first 2 principal components of the fingerprints
        pca = PCA(n_components=2)
        pca.fit(sampled_fp)
        sampled_fp = pca.transform(sampled_fp)

        # plot the sampled fingerprints colored by cluster ID in PCA space
        plt.figure(figsize=(4, 4))
        plt.scatter(sampled_fp[:, 0], sampled_fp[:, 1], c=sampled_clusters, cmap='viridis', s=10)
        plt.colorbar(label='Cluster ID')
        plt.title(f'Sampled Molecular Fingerprints - {fp_col}')
        plt.xlabel('Principal Component 1')
        plt.ylabel('Principal Component 2')
        plt.savefig(f"{out_prefix}_{fp_col}_PCA_by_cluster.pdf")
        plt.tight_layout()
        plt.close()

        # plot the sampled fingerprints colored by label in PCA space
        plt.figure(figsize=(4, 4))
        plt.scatter(sampled_fp[:, 0], sampled_fp[:, 1], c=sampled_labels, cmap='viridis', s=10)
        plt.colorbar(label='Cluster ID')
        plt.title(f'Sampled Molecular Fingerprints - {fp_col}')
        plt.xlabel('Principal Component 1')
        plt.ylabel('Principal Component 2')
        plt.savefig(f"{out_prefix}_{fp_col}_PCA_by_label.pdf")
        plt.tight_layout()
        plt.close()

        # compute umap coordinates of the sampled fingerprints
        umap = UMAP(n_components=2, random_state=42)
        umap_fp = umap.fit_transform(sampled_fp)

        # plot the sampled fingerprints colored by cluster ID in UMAP space
        plt.figure(figsize=(4, 4))
        plt.scatter(umap_fp[:, 0], umap_fp[:, 1], c=sampled_clusters, cmap='viridis', s=10)
        plt.colorbar(label='Cluster ID')
        plt.title(f'Sampled Molecular Fingerprints - {fp_col}')
        plt.xlabel('UMAP 1')
        plt.ylabel('UMAP 2')
        plt.savefig(f"{out_prefix}_{fp_col}_UMAP_by_cluster.pdf")
        plt.tight_layout()
        plt.close()

        # plot the sampled fingerprints colored by label in UMAP space
        plt.figure(figsize=(4, 4))
        plt.scatter(umap_fp[:, 0], umap_fp[:, 1], c=sampled_labels, cmap='viridis', s=10)
        plt.colorbar(label='Cluster ID')
        plt.title(f'Sampled Molecular Fingerprints - {fp_col}')
        plt.xlabel('UMAP 1')
        plt.ylabel('UMAP 2')
        plt.savefig(f"{out_prefix}_{fp_col}_UMAP_by_label.pdf")
        plt.tight_layout()
        plt.close()

        # compute t-sne coordinates of the sampled fingerprints
        tsne = TSNE(n_components=2, random_state=42)
        tsne_fp = tsne.fit_transform(sampled_fp)

        # plot the sampled fingerprints colored by cluster ID in t-SNE space
        plt.figure(figsize=(4, 4))
        plt.scatter(tsne_fp[:, 0], tsne_fp[:, 1], c=sampled_clusters, cmap='viridis', s=10)
        plt.colorbar(label='Cluster ID')
        plt.title(f'Sampled Molecular Fingerprints - {fp_col}')
        plt.xlabel('t-SNE 1')
        plt.ylabel('t-SNE 2')
        plt.savefig(f"{out_prefix}_{fp_col}_tSNE_by_cluster.pdf")
        plt.tight_layout()
        plt.close()

        # plot the sampled fingerprints colored by label in t-SNE space
        plt.figure(figsize=(4, 4))
        plt.scatter(tsne_fp[:, 0], tsne_fp[:, 1], c=sampled_labels, cmap='viridis', s=10)
        plt.colorbar(label='Cluster ID')
        plt.title(f'Sampled Molecular Fingerprints - {fp_col}')
        plt.xlabel('t-SNE 1')
        plt.ylabel('t-SNE 2')
        plt.savefig(f"{out_prefix}_{fp_col}_tSNE_by_label.pdf")
        plt.tight_layout()
        plt.close()

    # plot the frequency of each cluster, splitting the bar by label
    plt.figure(figsize=(4, 4))
    cluster_counts = np.bincount(cluster_id)
    unique_labels = np.unique(label)
    label_counts = np.zeros((len(unique_labels), len(cluster_counts)))
    for i, lbl in enumerate(unique_labels):
        label_counts[i] = np.bincount(cluster_id[label == lbl], minlength=len(cluster_counts))
    bar_width = 0.8 / len(unique_labels)
    for i, lbl in enumerate(unique_labels):
        plt.bar(np.arange(len(cluster_counts)) + i * bar_width, label_counts[i], width=bar_width, label=lbl)
    plt.title('Cluster Frequency by Label')
    plt.xlabel('Cluster ID')
    plt.ylabel('Frequency')
    plt.xticks(rotation=90)
    plt.legend(title='Label')
    plt.tight_layout()
    plt.savefig(f"{out_prefix}_cluster_frequency_by_label.pdf")

    cluster_counts = np.bincount(cluster_id)
    plt.figure(figsize=(4, 4))
    plt.bar(range(len(cluster_counts)), cluster_counts)
    plt.title('Cluster Frequency')
    plt.xlabel('Cluster ID')
    plt.ylabel('Frequency')
    plt.xticks(rotation=90)
    plt.tight_layout()
    plt.savefig(f"{out_prefix}_cluster_frequency.pdf")
    plt.close() 


if __name__ == "__main__":
    main()
