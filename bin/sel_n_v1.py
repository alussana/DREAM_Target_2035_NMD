#!/usr/bin/env python3

import sys
import pandas as pd
from sel_n import sel_n_advanced
from sel_n import add_selection_column

def main():
    # Parse command line arguments
    input_tsv = sys.argv[1]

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

    sel_200 = sel_n_advanced(df, 200)
    sel_500 = sel_n_advanced(df, 500)

    df = add_selection_column(df, sel_200, "Sel_200")
    df = add_selection_column(df, sel_500, "Sel_500")

    df.rename(columns={"Prediction": "Score"}, inplace=True)
    
    df.drop(columns=["ClusterID"], inplace=True)

    df = df.loc[:, ["RandomID","Sel_200","Sel_500","Score"]]

    print(df.to_csv(sep=",", index=False, header=True))

    
if __name__ == "__main__":
    main()
