#!/usr/bin/env python3

import sys
import pandas as pd
import numpy as np
import dask.dataframe as dd
import dask.array as da
from rdkit import DataStructs
from rdkit.ML.Cluster import Butina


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



def cluster_fingerprints(fp_array, cutoff=0.2):
    """
    Cluster molecular fingerprints using the Butina algorithm.

    Parameters:
    -----------
    fp_array : numpy.ndarray
        A 2D numpy array where each row represents a molecular fingerprint
    cutoff : float, optional (default=0.2)
        The similarity cutoff. Molecules with similarity >= (1-cutoff) will be grouped together.
        Lower values create more clusters.

    Returns:
    --------
    numpy.ndarray
        An array of integers the same length as fp_array's first dimension,
        where each integer represents the cluster ID for the corresponding molecule.
    """
    # Calculate the number of molecules
    num_mols = fp_array.shape[0]

    # Calculate the distance matrix (using Tanimoto distance)
    distance_matrix = []
    
    for i in range(num_mols):
        distances = []

        for j in range(i):
            # Convert the fingerprints to explicit bit vectors
            numpy_fp1 = np.array(fp_array[i])
            numpy_fp2 = np.array(fp_array[j])
            bitvect1 = DataStructs.ExplicitBitVect(len(numpy_fp1))
            bitvect2 = DataStructs.ExplicitBitVect(len(numpy_fp2))

            # Set the bits that are 1 in the numpy array
            for i, bit in enumerate(numpy_fp1):
                if bit:
                    bitvect1.SetBit(i)
                    
            for i, bit in enumerate(numpy_fp2):
                if bit:
                    bitvect2.SetBit(i)

            # Calculate Tanimoto similarity
            distance = 1 - DataStructs.TanimotoSimilarity(bitvect1, bitvect2)

            # Append the distance to the list
            distances.append(distance)

        # obtain the distance matrix
        distance_matrix.extend(distances)

    # Cluster the data using Butina algorithm
    clusters = Butina.ClusterData(distance_matrix, num_mols, cutoff, isDistData=True)

    # Convert clustering results to array of cluster IDs
    cluster_assignments = np.zeros(num_mols, dtype=np.int32)
    for cluster_idx, cluster in enumerate(clusters):
        for mol_idx in cluster:
            cluster_assignments[mol_idx] = cluster_idx

    return cluster_assignments


"""
input_pq = "input/parquet_file.pq"
fp_col = "ECFP4"
cutoff = 0.4
out_pq = "dataset/train_clustered.pq"
"""


def main():
    input_pq = sys.argv[1]
    fp_col = sys.argv[2]
    cutoff = float(sys.argv[3])
    out_pq = sys.argv[4]

    # load all fingerprints of the fp_col type
    df = read_parquet_file(input_pq, columns=[fp_col])

    # convert the column to a numpy array
    fp_array = process_column_to_array(df, fp_col)

    # clouster fingerprints, get cluster id for each molecule
    cluster_id = cluster_fingerprints(fp_array=fp_array, cutoff=cutoff)

    # add cluster id to the parquet dataset as a new column "CLUSTER_ID"
    ddf = dd.read_parquet(input_pq)
    dask_array = da.from_array(cluster_id, chunks=ddf.partitions.npartitions)
    ddf["CLUSTER_ID"] = dask_array

    # save the new parquet dataset
    ddf.to_parquet(
        out_pq,
        engine="pyarrow",
        compression="snappy",
        write_options={"use_compression": True},
    )


if __name__ == "__main__":
    main()
