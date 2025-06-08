#!/usr/bin/env python3

import sys
import pandas as pd
import numpy as np
from rdkit import DataStructs
from rdkit.ML.Cluster import Butina
from sklearn.cluster import MiniBatchKMeans, DBSCAN
import multiprocessing
from functools import partial
import pickle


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


def tanimoto_distance_batch(fp_array, start_idx, end_idx, threshold=0.6):
    """
    Calculate Tanimoto distances for a batch of fingerprints against all others,
    but only return indices of pairs that meet the similarity threshold.
    """
    similar_pairs = []
    
    # Convert batch fingerprints to RDKit ExplicitBitVect objects once
    batch_bitvects = []
    for i in range(start_idx, end_idx):
        numpy_fp = np.array(fp_array[i])
        bitvect = DataStructs.ExplicitBitVect(len(numpy_fp))
        for bit_idx, bit in enumerate(numpy_fp):
            if bit:
                bitvect.SetBit(bit_idx)
        batch_bitvects.append(bitvect)
    
    # Convert all other fingerprints to RDKit ExplicitBitVect objects once
    all_bitvects = []
    for i in range(len(fp_array)):
        if i < start_idx or i >= end_idx:  # Skip batch molecules
            numpy_fp = np.array(fp_array[i])
            bitvect = DataStructs.ExplicitBitVect(len(numpy_fp))
            for bit_idx, bit in enumerate(numpy_fp):
                if bit:
                    bitvect.SetBit(bit_idx)
            all_bitvects.append((i, bitvect))
    
    # For each fingerprint in the batch
    for batch_idx, batch_bitvect in enumerate(batch_bitvects):
        fp_idx = start_idx + batch_idx
        
        # Compare with all fingerprints (except those already processed)
        for other_idx, other_bitvect in all_bitvects:
            if other_idx < fp_idx:  # Avoid duplicate comparisons
                similarity = DataStructs.TanimotoSimilarity(batch_bitvect, other_bitvect)
                if similarity >= threshold:
                    similar_pairs.append((fp_idx, other_idx, 1.0 - similarity))
    
    return similar_pairs


def parallel_tanimoto_clustering(fp_array, cutoff=0.2, similarity_threshold=0.6, batch_size=1000):
    """
    Parallelized implementation of Tanimoto distance calculation and Butina clustering
    """
    num_mols = fp_array.shape[0]
    
    # Break the molecules into batches for parallel processing
    num_cpus = multiprocessing.cpu_count()
    
    batches = []
    for i in range(0, num_mols, batch_size):
        end_idx = min(i + batch_size, num_mols)
        batches.append((i, end_idx))
    
    # Process batches in parallel
    pool = multiprocessing.Pool(processes=num_cpus)
    batch_func = partial(tanimoto_distance_batch, fp_array, threshold=1.0-cutoff)
    results = []
    
    for i, (start_idx, end_idx) in enumerate(batches):
        results.append(pool.apply_async(batch_func, (start_idx, end_idx)))
    
    # Collect all distance pairs that meet the threshold
    distance_data = []
    mol_indices = set()
    
    for i, result in enumerate(results):
        batch_distances = result.get()
        distance_data.extend(batch_distances)
        for fp_idx, other_idx, _ in batch_distances:
            mol_indices.add(fp_idx)
            mol_indices.add(other_idx)
    
    pool.close()
    pool.join()
    
    # Format distance data for Butina algorithm
    dists = []
    for i, j, dist in distance_data:
        dists.append((i, j, dist))
    
    # Cluster only molecules that have significant similarities
    clusters = Butina.ClusterData(dists, num_mols, cutoff, isDistData=True)
    centroids = [cluster[0] for cluster in clusters]
    
    # Convert clustering results to array of cluster IDs
    cluster_assignments = np.zeros(num_mols, dtype=np.int32) - 1  # -1 for unclustered molecules
    for cluster_idx, cluster in enumerate(clusters):
        for mol_idx in cluster:
            cluster_assignments[mol_idx] = cluster_idx
    
    # Assign remaining molecules to their own singleton clusters
    next_cluster_id = max(cluster_assignments) + 1
    for i in range(num_mols):
        if cluster_assignments[i] == -1:
            cluster_assignments[i] = next_cluster_id
            next_cluster_id += 1
    
    return (cluster_assignments, centroids)


def kmeans_clustering(fp_array, n_clusters=1000, batch_size=1000, random_state=42):
    """
    Use MiniBatchKMeans for faster clustering of large datasets
    """
    kmeans = MiniBatchKMeans(
        n_clusters=n_clusters,
        batch_size=batch_size,
        random_state=random_state,
        verbose=1
    )
    cluster_fit = kmeans.fit(fp_array)
    cluster_assignments = cluster_fit.predict(fp_array)
    return (cluster_assignments, cluster_fit.cluster_centers_)


"""
input_pq = "input/parquet_file.pq"
fp_col = "ECFP4"
cutoff = 0.4
method = "kmeans"
n_clusters = 30
out_pq = "dataset/train_clustered.pq"
out_centroids = "dataset/train_centroids.pkl"
"""

def main():
    # Parse command line arguments
    input_pq = sys.argv[1]
    fp_col = sys.argv[2]
    cutoff = float(sys.argv[3])
    method = sys.argv[4]
    n_clusters = int(sys.argv[5])
    out_pq = sys.argv[6]
    out_centroids = sys.argv[7]
    
    # Load fingerprints
    df = read_parquet_file(input_pq, columns=[fp_col])
    fp_array = process_column_to_array(df, fp_col)
    
    # Choose clustering method
    if method == "kmeans":
        cluster_id, centroid = kmeans_clustering(fp_array, n_clusters=n_clusters)
    elif method == "tanimoto":
        cluster_id, centroid = parallel_tanimoto_clustering(fp_array, cutoff=cutoff)
    else:
        print(f"Unknown method: {method}; method must be 'kmeans' or 'tanimoto'")
        sys.exit(1)
    
    # Add cluster ID to the parquet dataset
    # Read the full dataset with pandas
    full_df = pd.read_parquet(input_pq)

    # Add cluster IDs
    full_df["CLUSTER_ID"] = cluster_id

    # Write back to parquet
    full_df.to_parquet(
        out_pq,
        engine="pyarrow",
        compression="snappy"
    )

    # Write cluster centroids (coordinates for kmeans, points for tanimoto)
    with open(out_centroids, "wb") as f:
        pickle.dump(centroid, f)


if __name__ == "__main__":
    main()
