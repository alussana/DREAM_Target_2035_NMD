#!/usr/bin/env python3

import sys
import polars as pl

def main():
    scoring_file = sys.argv[1]
    scoring_column = sys.argv[2]
    test_pq = sys.argv[3]
    out_txt = sys.argv[4] # list of SMILES

    scoring = pl.read_csv(scoring_file, separator='\t')

    test = pl.read_parquet(test_pq, columns=["RandomID", "SMILES"])

    smiles = (scoring
        .join(test, on="RandomID")
        .sort(scoring_column, descending=True)
        .select("SMILES"))

    smiles.write_csv(out_txt)


if __name__ == "__main__":
    main()
