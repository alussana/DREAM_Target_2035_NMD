#!/usr/bin/env python3

import sys
import pandas as pd
from sel_n import sel_n_advanced
from sel_n import add_selection_column
import matplotlib.pyplot as plt
import seaborn as sns


def main():
    input_tsv = sys.argv[1]
    out_pdf = sys.argv[2]

    df = pd.read_csv(
        input_tsv,
        sep="\t",
        dtype={
            "RandomID": str,
            "Prediction": float,
            "ClusterID": str
        },
        usecols=["RandomID", "Prediction", "ClusterID"]
    )

    sel_50 = sel_n_advanced(df, 50)

    df = add_selection_column(df, sel_50, "Sel_50")

    df.rename(columns={"Prediction": "Score"}, inplace=True)

    # plot top 50 selection scores by cluster
    data_df = df.loc[df["Sel_50"] == 1]
    sns.swarmplot(data=data_df, x="ClusterID", y="Score")
    plt.tight_layout()
    plt.savefig(out_pdf)
    
    df.drop(columns=["ClusterID"], inplace=True)

    df = df.loc[:, ["RandomID","Sel_50","Score"]]

    print(df.to_csv(sep=",", index=False, header=True))

    
if __name__ == "__main__":
    main()
