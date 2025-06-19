#!/usr/bin/env python3

import sys
import pandas as pd
import numpy as np
import torch
from delvaeformer.dataset import StratDELDataset


def read_parquet_file(file_path, columns=None, nrows=None):
    df = pd.read_parquet(file_path, columns=columns, engine="pyarrow")
    if nrows is not None:
        df = df.head(nrows)
    return df


def process_column_to_tensor(df, column_name):
    """Convert a dataframe column to a PyTorch tensor"""
    if isinstance(df[column_name].iloc[0], str):
        # Column is string, needs conversion
        np_array = np.stack(
            df[column_name].apply(lambda x: np.fromstring(x, sep=",", dtype=np.float32))
        )
    else:
        # Column is already array-like
        np_array = np.stack(df[column_name])

    # Convert numpy array to PyTorch tensor
    return torch.tensor(np_array, dtype=torch.float32)


def main():
    # Parse command line arguments
    input_pq = sys.argv[1]
    out_pt = sys.argv[2]

    # Load all required columns at once for efficiency
    required_columns = [
        "ECFP4",
        "ECFP6",
        "FCFP4",
        "FCFP6",
        "TOPTOR",
        "MACCS",
        "RDK",
        "AVALON",
        "ATOMPAIR",
        "MW",
        "ALOGP",
        "CLUSTER_ID",
        "LABEL",
    ]

    df = read_parquet_file(input_pq, columns=required_columns)

    # Process all columns to tensors
    tensors = {}
    for col in required_columns[:-1]:  # Process all fingerprints and cluster ID
        tensors[col] = process_column_to_tensor(df, col)

    # Process target labels
    y = process_column_to_tensor(df, "LABEL")

    # Create the dataset
    dataset = StratDELDataset(
        ECFP4=tensors["ECFP4"],
        ECFP6=tensors["ECFP6"],
        FCFP4=tensors["FCFP4"],
        FCFP6=tensors["FCFP6"],
        TOPTOR=tensors["TOPTOR"],
        MACCS=tensors["MACCS"],
        RDK=tensors["RDK"],
        AVALON=tensors["AVALON"],
        ATOMPAIR=tensors["ATOMPAIR"],
        MW=tensors["MW"],
        ALOGP=tensors["ALOGP"],
        CLUSTER_ID=tensors["CLUSTER_ID"],
        y=y,
    )

    # Save the dataset
    torch.save(dataset, out_pt)


if __name__ == "__main__":
    main()
