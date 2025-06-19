#!/usr/bin/env python3

import sys
import polars as pl

def main():
    scoring_file = sys.argv[1]
    scoring_column = sys.argv[2]
    top_n = int(sys.argv[3])
    test_pq = sys.argv[4]
    out_txt = sys.argv[5] # list of SMILES

    scoring = pl.read_csv(scoring_file, separator='\t')
    top_scoring = scoring.sort(scoring_column, descending=True)[:top_n]

    test = pl.read_parquet(test_pq, columns=["RandomID", "SMILES"])

    smiles = top_scoring.join(test, on="RandomID").select("SMILES")
    smiles.write_csv(out_txt)


if __name__ == "__main__":
    main()
