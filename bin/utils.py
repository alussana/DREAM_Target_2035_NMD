#!/usr/bin/env python3

import numpy as np
import pandas as pd
from rdkit import DataStructs
from rdkit.ML.Cluster import Butina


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

label_name = ["LABEL"]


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
        sims = []
        for j in range(i):
            # Calculate Tanimoto similarity
            sim = 1 - DataStructs.TanimotoSimilarity(
                DataStructs.cDataStructs.ConvertToExplicit(fp_array[i].tolist()),
                DataStructs.cDataStructs.ConvertToExplicit(fp_array[j].tolist()),
            )
            sims.append(sim)
        distance_matrix.extend(sims)

    # Cluster the data using Butina algorithm
    clusters = Butina.ClusterData(distance_matrix, num_mols, cutoff, isDistData=True)

    # Convert clustering results to array of cluster IDs
    cluster_assignments = np.zeros(num_mols, dtype=np.int32)
    for cluster_idx, cluster in enumerate(clusters):
        for mol_idx in cluster:
            cluster_assignments[mol_idx] = cluster_idx

    return cluster_assignments


# Alternative implementation using scipy for distance calculation
def cluster_fingerprints_scipy(fp_array, cutoff=0.2):
    """
    Alternative implementation using scipy for distance calculation.
    May be faster for large datasets.

    Parameters:
    -----------
    fp_array : numpy.ndarray
        A 2D numpy array where each row represents a molecular fingerprint
    cutoff : float, optional (default=0.2)
        The similarity cutoff. Molecules with similarity >= (1-cutoff) will be grouped together.

    Returns:
    --------
    numpy.ndarray
        An array of integers representing cluster assignments
    """
    from scipy.spatial.distance import pdist, squareform
    import numpy as np
    from rdkit.ML.Cluster import Butina

    # Calculate distance matrix using scipy
    # Note: pdist with 'jaccard' metric is equivalent to Tanimoto distance for binary vectors
    dists = pdist(fp_array, metric="jaccard")

    # Cluster the data using Butina algorithm
    num_mols = fp_array.shape[0]
    clusters = Butina.ClusterData(dists, num_mols, cutoff, isDistData=True)

    # Convert clustering results to array of cluster IDs
    cluster_assignments = np.zeros(num_mols, dtype=np.int32)
    for cluster_idx, cluster in enumerate(clusters):
        for mol_idx in cluster:
            cluster_assignments[mol_idx] = cluster_idx

    return cluster_assignments


# Example usage:
if __name__ == "__main__":
    # Generate some dummy fingerprint data for testing
    from rdkit import Chem
    from rdkit.Chem import AllChem

    # Create some sample molecules
    smiles_list = [
        "CCO",  # ethanol
        "CCCO",  # 1-propanol
        "CCCCO",  # 1-butanol
        "c1ccccc1",  # benzene
        "c1ccccc1O",  # phenol
        "c1ccccc1Cl",  # chlorobenzene
    ]

    mols = [Chem.MolFromSmiles(s) for s in smiles_list]

    # Generate Morgan fingerprints
    fps = []
    for mol in mols:
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=1024)
        arr = np.zeros((1,))
        DataStructs.ConvertToNumpyArray(fp, arr)
        fps.append(arr)

    fps_array = np.vstack(fps)

    # Cluster the fingerprints
    cluster_ids = cluster_fingerprints(fps_array, cutoff=0.5)

    print("Molecules and their cluster assignments:")
    for smiles, cluster_id in zip(smiles_list, cluster_ids):
        print(f"{smiles}: Cluster {cluster_id}")
