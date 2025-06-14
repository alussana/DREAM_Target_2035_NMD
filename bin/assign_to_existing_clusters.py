#!/usr/bin/env python3

import sys
import pandas as pd
import numpy as np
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


def assign_to_kmeans_clusters(fp_array, centroid):
    """
    Assign FPs to the nearest centroid.

    As far as I understand, MiniBatchKmeans uses the Euclidean distance.
    """
    cluster_id = []
    for fp in fp_array:
        min_dist = np.sum((fp - centroid[0])**2)
        min_cluster = 0
        for (cluster, center) in enumerate(centroid[1:], 1):
            dist = np.sum((fp - center)**2)
            if dist < min_dist:
                min_dist = dist
                min_cluster = cluster
        cluster_id.append(min_cluster)
    return cluster_id


def assign_to_tanimoto_clusters(fp_array, centroid, cutoff):
    raise NotImplementedError


def main():
    # Parse command line arguments
    input_pq = sys.argv[1]
    input_centroid = sys.argv[2]
    fp_col = sys.argv[3]
    cutoff = float(sys.argv[4])
    method = sys.argv[5]
    out_pq = sys.argv[6]
    
    # Load fingerprints
    df = read_parquet_file(input_pq, columns=[fp_col])
    fp_array = process_column_to_array(df, fp_col)

    with open(input_centroid, "rb") as f:
        centroid = pickle.load(f)
    
    # Choose clustering method
    if method == "kmeans":
        cluster_id = assign_to_kmeans_clusters(fp_array, centroid)
    elif method == "tanimoto":
        cluster_id = assign_to_tanimoto_clusters(fp_array, centroid, cutoff=cutoff)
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


if __name__ == "__main__":
    main()
