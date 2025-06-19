#!/usr/bin/env python3

"""
Calculate the similarity between two series of fingerprints.
"""

import sys
import polars as pl
import numpy as np
from rdkit import DataStructs

def tanimoto(fp1, fp2):
    assert fp1.dtype == pl.Boolean
    assert fp2.dtype == pl.Boolean
    return (fp1 & fp2).sum() / (fp1 | fp2).sum()


def tanimoto_rdkit_test(fp1, fp2):
    """
    Function used to test that the RDKIT implementation returns the same value as
    our own.
    """
    assert fp1.dtype == pl.Int32
    assert fp2.dtype == pl.Int32
    numpy_fp1 = np.array(fp1)
    bitvect1 = DataStructs.ExplicitBitVect(len(numpy_fp1))
    for bit_idx, bit in enumerate(numpy_fp1):
        if bit:
            bitvect1.SetBit(bit_idx)
    numpy_fp2 = np.array(fp2)
    bitvect2 = DataStructs.ExplicitBitVect(len(numpy_fp2))
    for bit_idx, bit in enumerate(numpy_fp2):
        if bit:
            bitvect2.SetBit(bit_idx)
    bfp1 = fp1 > 0
    bfp2 = fp2 > 0
    assert (np.array(bitvect1, dtype=bool) == np.array(bfp1)).sum() == len(fp1)
    assert (np.array(bitvect2, dtype=bool) == np.array(bfp2)).sum() == len(fp1)
    similarity_custom = (bfp1 & bfp2).sum() / (bfp1 | bfp2).sum()
    similarity = DataStructs.TanimotoSimilarity(bitvect1, bitvect2)
    assert similarity_custom == similarity
    return similarity


def max_tanimoto(known_fp_list, test_fp):
    max_t = 0
    which_max = 0
    for (i, known_fp) in enumerate(known_fp_list):
        t = tanimoto(test_fp, known_fp)
        if t > max_t:
            max_t = t
            which_max = i
    return (max_t, which_max)


def main():
    input_pq1 = sys.argv[1]
    input_pq2 = sys.argv[2]
    fp_col = sys.argv[3]
    out_tsv = sys.argv[4]

    known_pq = pl.read_parquet(input_pq1, columns=[fp_col])
    known_bfp_list = pl.Series(x > 0 for x in known_pq[fp_col])
    test_pq = pl.read_parquet(input_pq2, columns=["RandomID", fp_col])
    test_pq = test_pq.with_columns(
        pl.col(fp_col)
        .str.split(',')
        .cast(pl.List(pl.Int32))
    )

    m = [max_tanimoto(known_bfp_list, test_fp > 0) for test_fp in test_pq[fp_col]]
    dist = pl.DataFrame(m, orient="row", schema=["max_similarity", "compound_id"]).with_columns(
        test_pq["RandomID"]
        .alias("RandomID")
    ).select(
        ["RandomID", "max_similarity", "compound_id"]
    )
    dist.write_csv(out_tsv, separator='\t')


if __name__ == "__main__":
    main()
