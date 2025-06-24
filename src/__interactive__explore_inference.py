#!/usr/bin/env python

import pandas as pd
from sel_n import sel_n_advanced
from sel_n import add_selection_column
import matplotlib.pyplot as plt
import seaborn as sns


def main():
    df_delvaeformer_tsv = "DELVAEFormer/inference_results.tsv"
    df_hipredelformer_tsv = "HiPreDELFormer/inference_results.tsv"

    delvaeformer_df = pd.read_csv(df_delvaeformer_tsv, sep="\t")
    sel_10000 = sel_n_advanced(delvaeformer_df, 10000)
    delvaeformer_df = add_selection_column(delvaeformer_df, sel_10000, "DELVAEFormer_Sel_10000")
    delvaeformer_df = delvaeformer_df.rename(columns={'Prediction': 'DELVAEFormer_score'})
    
    hipredelformer_df = pd.read_csv(df_hipredelformer_tsv, sep="\t")
    sel_10000 = sel_n_advanced(hipredelformer_df, 10000)
    hipredelformer_df = add_selection_column(hipredelformer_df, sel_10000, "HiPreDELFormer_Sel_10000")
    hipredelformer_df = hipredelformer_df.rename(columns={'Prediction': 'HiPreDELFormer_score'})

    df = pd.merge(delvaeformer_df, hipredelformer_df, 
                  on=['RandomID', 'ClusterID'], 
                  how='inner')

    df_sel = df.loc[(df["DELVAEFormer_Sel_10000"] == 1) & (df["HiPreDELFormer_Sel_10000"] == 1)]
    
    g = sns.jointplot(data=df_sel, x='DELVAEFormer_score', y='HiPreDELFormer_score', 
                      kind='reg', height=8)
    plt.tight_layout()
    plt.savefig("DELVAEFormer_HiPreDELFormer_Sel10000_intersection_jointplot.pdf")

if __name__ == "__main__":
    main()