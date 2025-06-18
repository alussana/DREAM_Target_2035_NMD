"""
Calculate the distance between two series of fingerprints.
"""

import polars as pl

def tanimoto(fp1, fp2):
    return (fp1 & fp2).sum() / (fp1 | fp2).sum()


def max_tanimoto(fp1, pq2):
    max_t = 0
    which_max = 0
    for (i, fp2) in enumerate(pq2):
        t = tanimoto(fp1, fp2)
        if t > max_t:
            max_t = t
            which_max = i
    return (max_t, which_max)


def read_bfp(pq_path, fp_col):
    df = pl.read_parquet(pq_path, columns=[fp_col])
    return pl.Series(x > 0 for x in df[fp_col])


def main():
    input_pq1 = sys.argv[1]
    input_pq2 = sys.argv[2]
    fp_col = sys.argv[3]
    out_pq = sys.argv[4]

    pq1 = read_bfp(input_pq1, fp_col)
    pq2 = read_bfp(input_pq2, fp_col)
    m = [max_tanimoto(fp1, pq2) for fp1 in pq1]
    dist = pl.DataFrame(m, orient="row")
    dist.to_parquet(
        out_pq,
        engine="pyarrow",
        compression="snappy"
    )


if __name__ == "__main__":
    main()
