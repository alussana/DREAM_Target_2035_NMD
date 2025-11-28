#!/usr/bin/env python3

import sys
import polars as pl


def min_max_scale(series):
    min_val = series.min()
    max_val = series.max()
    return (series - min_val) / (max_val - min_val)


def main():
    gnina_scores = sys.argv[1]
    test_pq = sys.argv[2]
    pred_tsv = sys.argv[3]
    out_txt = sys.argv[4]

    gnina = pl.read_csv(
        gnina_scores,
        separator='\t',
        has_header=False,
        new_columns=["SMILES", "minimizedAffinity", "CNNscore", "CNN_VS", "CNNaffinity_variance"]
    )

    test = pl.read_parquet(test_pq, columns=["RandomID", "SMILES"])

    test_gnina = (test
        .join(gnina, on="SMILES")
    )

    pred = pl.read_csv(pred_tsv, separator='\t')

    test_gnina_pred = (test_gnina
        .join(pred, on="RandomID")
    ).with_columns([
        min_max_scale(pl.col("Prediction")).alias("Prediction_scaled"),
        min_max_scale(pl.col("CNNscore")).alias("CNNscore_scaled")
    ])

    result = test_gnina_pred.with_columns(
        (
            pl.max_horizontal(["CNNscore_scaled", "Prediction_scaled"])
        ).alias("Prediction")
    ).select(
        ["RandomID", "Prediction", "ClusterID"]
    )

    result.write_csv(out_txt, separator='\t')


if __name__ == "__main__":
    main()
