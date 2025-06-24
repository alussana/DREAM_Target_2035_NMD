#!/usr/bin/env python3

import pandas as pd


def main():
    """
    interactively inspect the performance of DELVAEFormer and HiPreDELFormer models
    in stratified cross-validation and held out cluster cross-validation.
    This script reads the results from CSV files exported from Weights & Biases,
    processes the data, and computes ratios of performance metrics across different epochs
    and models.
    The script assumes that the CSV files are in the current working directory.
    """

    columns = ["Name", "val_roc_auc", "val_pr_auc", "ppv", "p_ppv"]

    # stratified cross-validation results
    #df = pd.read_csv("wandb_export_2025-06-24T09_28_03.055+01_00.csv")
    df = pd.read_csv("wandb_export_2025-06-24T15_25_27.232+01_00.csv")

    delvaeformer_stratcv_25_df = df.loc[(df["Name"].str.contains("delvaeformer")) & (df["epoch"]==24), columns].reset_index().drop(columns=["index"])
    delvaeformer_stratcv_25_df['Fold'] = delvaeformer_stratcv_25_df['Name'].str.extract(r'(\d+)').astype(int)
    delvaeformer_stratcv_25_df['Model'] = "delvaeformer"
    delvaeformer_stratcv_25_df.drop(columns=["Name"], inplace=True)
    delvaeformer_stratcv_25_df = delvaeformer_stratcv_25_df.groupby(["Model", "Fold"]).agg("mean").reset_index()

    delvaeformer_stratcv_32_df = df.loc[(df["Name"].str.contains("delvaeformer")) & (df["epoch"]==31), columns].reset_index().drop(columns=["index"])
    delvaeformer_stratcv_32_df['Fold'] = delvaeformer_stratcv_32_df['Name'].str.extract(r'(\d+)').astype(int)
    delvaeformer_stratcv_32_df['Model'] = "delvaeformer"
    delvaeformer_stratcv_32_df.drop(columns=["Name"], inplace=True)
    delvaeformer_stratcv_32_df = delvaeformer_stratcv_32_df.groupby(["Model", "Fold"]).agg("mean").reset_index()

    delvaeformer_stratcv_64_df = df.loc[(df["Name"].str.contains("delvaeformer")) & (df["epoch"]==63), columns].reset_index().drop(columns=["index"])
    delvaeformer_stratcv_64_df['Fold'] = delvaeformer_stratcv_64_df['Name'].str.extract(r'(\d+)').astype(int)
    delvaeformer_stratcv_64_df['Model'] = "delvaeformer"
    delvaeformer_stratcv_64_df.drop(columns=["Name"], inplace=True)
    delvaeformer_stratcv_64_df = delvaeformer_stratcv_64_df.groupby(["Model", "Fold"]).agg("mean").reset_index()

    delvaeformer_stratcv_128_df = df.loc[(df["Name"].str.contains("delvaeformer")) & (df["epoch"]==127), columns].reset_index().drop(columns=["index"])
    delvaeformer_stratcv_128_df['Fold'] = delvaeformer_stratcv_128_df['Name'].str.extract(r'(\d+)').astype(int)
    delvaeformer_stratcv_128_df['Model'] = "delvaeformer"
    delvaeformer_stratcv_128_df.drop(columns=["Name"], inplace=True)
    delvaeformer_stratcv_128_df = delvaeformer_stratcv_128_df.groupby(["Model", "Fold"]).agg("mean").reset_index()

    hipredelformer_stratcv_25_df = df.loc[(df["Name"].str.contains("hipredelformer")) & (df["epoch"]==24), columns].reset_index().drop(columns=["index"])
    hipredelformer_stratcv_25_df['Fold'] = hipredelformer_stratcv_25_df['Name'].str.extract(r'(\d+)').astype(int)
    hipredelformer_stratcv_25_df['Model'] = "hipredelformer"
    hipredelformer_stratcv_25_df.drop(columns=["Name"], inplace=True)
    hipredelformer_stratcv_25_df = hipredelformer_stratcv_25_df.groupby(["Model", "Fold"]).agg("mean").reset_index()

    hipredelformer_stratcv_32_df = df.loc[(df["Name"].str.contains("hipredelformer")) & (df["epoch"]==31), columns].reset_index().drop(columns=["index"])
    hipredelformer_stratcv_32_df['Fold'] = hipredelformer_stratcv_32_df['Name'].str.extract(r'(\d+)').astype(int)
    hipredelformer_stratcv_32_df['Model'] = "hipredelformer"
    hipredelformer_stratcv_32_df.drop(columns=["Name"], inplace=True)
    hipredelformer_stratcv_32_df = hipredelformer_stratcv_32_df.groupby(["Model", "Fold"]).agg("mean").reset_index()

    hipredelformer_stratcv_64_df = df.loc[(df["Name"].str.contains("hipredelformer")) & (df["epoch"]==63), columns].reset_index().drop(columns=["index"])
    hipredelformer_stratcv_64_df['Fold'] = hipredelformer_stratcv_64_df['Name'].str.extract(r'(\d+)').astype(int)
    hipredelformer_stratcv_64_df['Model'] = "hipredelformer"
    hipredelformer_stratcv_64_df.drop(columns=["Name"], inplace=True)
    hipredelformer_stratcv_64_df = hipredelformer_stratcv_64_df.groupby(["Model", "Fold"]).agg("mean").reset_index()

    hipredelformer_stratcv_128_df = df.loc[(df["Name"].str.contains("hipredelformer")) & (df["epoch"]==127), columns].reset_index().drop(columns=["index"])
    hipredelformer_stratcv_128_df['Fold'] = hipredelformer_stratcv_128_df['Name'].str.extract(r'(\d+)').astype(int)
    hipredelformer_stratcv_128_df['Model'] = "hipredelformer"
    hipredelformer_stratcv_128_df.drop(columns=["Name"], inplace=True)
    hipredelformer_stratcv_128_df = hipredelformer_stratcv_128_df.groupby(["Model", "Fold"]).agg("mean").reset_index()


    # held out cluster cross-validation results 
    #df = pd.read_csv("wandb_export_2025-06-24T09_39_59.242+01_00.csv")
    df = pd.read_csv("wandb_export_2025-06-24T15_29_01.258+01_00.csv")

    delvaeformer_cv_25_df = df.loc[(df["Name"].str.contains("delvaeformer")) & (df["epoch"]==24), columns].reset_index().drop(columns=["index"])
    delvaeformer_cv_25_df['Fold'] = delvaeformer_cv_25_df['Name'].str.extract(r'(\d+)').astype(int)
    delvaeformer_cv_25_df['Model'] = "delvaeformer"
    delvaeformer_cv_25_df.drop(columns=["Name"], inplace=True)
    delvaeformer_cv_25_df = delvaeformer_cv_25_df.groupby(["Model", "Fold"]).agg("mean").reset_index()

    delvaeformer_cv_32_df = df.loc[(df["Name"].str.contains("delvaeformer")) & (df["epoch"]==31), columns].reset_index().drop(columns=["index"])
    delvaeformer_cv_32_df['Fold'] = delvaeformer_cv_32_df['Name'].str.extract(r'(\d+)').astype(int)
    delvaeformer_cv_32_df['Model'] = "delvaeformer"
    delvaeformer_cv_32_df.drop(columns=["Name"], inplace=True)
    delvaeformer_cv_32_df = delvaeformer_cv_32_df.groupby(["Model", "Fold"]).agg("mean").reset_index()

    delvaeformer_cv_64_df = df.loc[(df["Name"].str.contains("delvaeformer")) & (df["epoch"]==63), columns].reset_index().drop(columns=["index"])
    delvaeformer_cv_64_df['Fold'] = delvaeformer_cv_64_df['Name'].str.extract(r'(\d+)').astype(int)
    delvaeformer_cv_64_df['Model'] = "delvaeformer"
    delvaeformer_cv_64_df.drop(columns=["Name"], inplace=True)
    delvaeformer_cv_64_df = delvaeformer_cv_64_df.groupby(["Model", "Fold"]).agg("mean").reset_index()

    delvaeformer_cv_128_df = df.loc[(df["Name"].str.contains("delvaeformer")) & (df["epoch"]==127), columns].reset_index().drop(columns=["index"])
    delvaeformer_cv_128_df['Fold'] = delvaeformer_cv_128_df['Name'].str.extract(r'(\d+)').astype(int)
    delvaeformer_cv_128_df['Model'] = "delvaeformer"
    delvaeformer_cv_128_df.drop(columns=["Name"], inplace=True)
    delvaeformer_cv_128_df = delvaeformer_cv_128_df.groupby(["Model", "Fold"]).agg("mean").reset_index()

    hipredelformer_cv_25_df = df.loc[(df["Name"].str.contains("hipredelformer")) & (df["epoch"]==24), columns].reset_index().drop(columns=["index"])
    hipredelformer_cv_25_df['Fold'] = hipredelformer_cv_25_df['Name'].str.extract(r'(\d+)').astype(int)
    hipredelformer_cv_25_df['Model'] = "hipredelformer"
    hipredelformer_cv_25_df.drop(columns=["Name"], inplace=True)
    hipredelformer_cv_25_df = hipredelformer_cv_25_df.groupby(["Model", "Fold"]).agg("mean").reset_index()

    hipredelformer_cv_32_df = df.loc[(df["Name"].str.contains("hipredelformer")) & (df["epoch"]==31), columns].reset_index().drop(columns=["index"])
    hipredelformer_cv_32_df['Fold'] = hipredelformer_cv_32_df['Name'].str.extract(r'(\d+)').astype(int)
    hipredelformer_cv_32_df['Model'] = "hipredelformer"
    hipredelformer_cv_32_df.drop(columns=["Name"], inplace=True)
    hipredelformer_cv_32_df = hipredelformer_cv_32_df.groupby(["Model", "Fold"]).agg("mean").reset_index()

    hipredelformer_cv_64_df = df.loc[(df["Name"].str.contains("hipredelformer")) & (df["epoch"]==63), columns].reset_index().drop(columns=["index"])
    hipredelformer_cv_64_df['Fold'] = hipredelformer_cv_64_df['Name'].str.extract(r'(\d+)').astype(int)
    hipredelformer_cv_64_df['Model'] = "hipredelformer"
    hipredelformer_cv_64_df.drop(columns=["Name"], inplace=True)
    hipredelformer_cv_64_df = hipredelformer_cv_64_df.groupby(["Model", "Fold"]).agg("mean").reset_index()

    hipredelformer_cv_128_df = df.loc[(df["Name"].str.contains("hipredelformer")) & (df["epoch"]==127), columns].reset_index().drop(columns=["index"])
    hipredelformer_cv_128_df['Fold'] = hipredelformer_cv_128_df['Name'].str.extract(r'(\d+)').astype(int)
    hipredelformer_cv_128_df['Model'] = "hipredelformer"
    hipredelformer_cv_128_df.drop(columns=["Name"], inplace=True)
    hipredelformer_cv_128_df = hipredelformer_cv_128_df.groupby(["Model", "Fold"]).agg("mean").reset_index()



    # DELVAEFormer 32 epochs is best in held out cluster in cross-validation

    # held out cluster cross-validation epochs comparison for DELVAEFormer (128 vs 64)
    merged_df = delvaeformer_cv_128_df.merge(delvaeformer_cv_64_df, on=['Model', 'Fold'], suffixes=('_128', '_64'))
    ratio_columns = ['val_roc_auc', 'val_pr_auc', 'ppv', 'p_ppv']
    ratio_df = merged_df[['Model', 'Fold']].copy()
    for col in ratio_columns:
        ratio_df[col] = merged_df[f'{col}_128'] / merged_df[f'{col}_64']

    # held out cluster cross-validation epochs comparison for DELVAEFormer (64 vs 32)
    merged_df = delvaeformer_cv_64_df.merge(delvaeformer_cv_32_df, on=['Model', 'Fold'], suffixes=('_64', '_32'))
    ratio_columns = ['val_roc_auc', 'val_pr_auc', 'ppv', 'p_ppv']
    ratio_df = merged_df[['Model', 'Fold']].copy()
    for col in ratio_columns:
        ratio_df[col] = merged_df[f'{col}_64'] / merged_df[f'{col}_32']

    # held out cluster cross-validation epochs comparison for DELVAEFormer (32 vs 25)
    merged_df = delvaeformer_cv_32_df.merge(delvaeformer_cv_25_df, on=['Model', 'Fold'], suffixes=('_32', '_25'))
    ratio_columns = ['val_roc_auc', 'val_pr_auc', 'ppv', 'p_ppv']
    ratio_df = merged_df[['Model', 'Fold']].copy()
    for col in ratio_columns:
        ratio_df[col] = merged_df[f'{col}_32'] / merged_df[f'{col}_25']

    # held out cluster cross-validation epochs comparison for DELVAEFormer (25 vs 32)
    merged_df = delvaeformer_cv_25_df.merge(delvaeformer_cv_32_df, on=['Model', 'Fold'], suffixes=('_25', '_32'))
    ratio_columns = ['val_roc_auc', 'val_pr_auc', 'ppv', 'p_ppv']
    ratio_df = merged_df[['Model', 'Fold']].copy()
    for col in ratio_columns:
        ratio_df[col] = merged_df[f'{col}_25'] / merged_df[f'{col}_32']



    # HiPreDELFormer 32 epochs is best in held out cluster in cross-validation

    # held out cluster cross-validation epochs comparison for HiPreDELFormer (128 vs 64)
    merged_df = hipredelformer_cv_128_df.merge(hipredelformer_cv_64_df, on=['Model', 'Fold'], suffixes=('_128', '_64'))
    ratio_columns = ['val_roc_auc', 'val_pr_auc', 'ppv', 'p_ppv']
    ratio_df = merged_df[['Model', 'Fold']].copy()
    for col in ratio_columns:
        ratio_df[col] = merged_df[f'{col}_128'] / merged_df[f'{col}_64']

    # held out cluster cross-validation epochs comparison for HiPreDELFormer (64 vs 32)
    merged_df = hipredelformer_cv_64_df.merge(hipredelformer_cv_32_df, on=['Model', 'Fold'], suffixes=('_64', '_32'))
    ratio_columns = ['val_roc_auc', 'val_pr_auc', 'ppv', 'p_ppv']
    ratio_df = merged_df[['Model', 'Fold']].copy()
    for col in ratio_columns:
        ratio_df[col] = merged_df[f'{col}_64'] / merged_df[f'{col}_32']

    # held out cluster cross-validation epochs comparison for HiPreDELFormer (32 vs 25)
    merged_df = hipredelformer_cv_32_df.merge(hipredelformer_cv_25_df, on=['Model', 'Fold'], suffixes=('_32', '_25'))
    ratio_columns = ['val_roc_auc', 'val_pr_auc', 'ppv', 'p_ppv']
    ratio_df = merged_df[['Model', 'Fold']].copy()
    for col in ratio_columns:
        ratio_df[col] = merged_df[f'{col}_32'] / merged_df[f'{col}_25']

    # held out cluster cross-validation epochs comparison for HiPreDELFormer (25 vs 32)
    merged_df = hipredelformer_stratcv_25_df.merge(hipredelformer_stratcv_32_df, on=['Model', 'Fold'], suffixes=('_25', '_32'))
    ratio_columns = ['val_roc_auc', 'val_pr_auc', 'ppv', 'p_ppv']
    ratio_df = merged_df[['Model', 'Fold']].copy()
    for col in ratio_columns:   
        ratio_df[col] = merged_df[f'{col}_25'] / merged_df[f'{col}_32']



    # DELVAEFormer 25 epochs is best in stratified cross-validation

    # stratified cross-validation results epochs comparison for DELVAEFormer (128 vs 64)
    merged_df = delvaeformer_stratcv_128_df.merge(delvaeformer_stratcv_64_df, on=['Model', 'Fold'], suffixes=('_128', '_64'))
    ratio_columns = ['val_roc_auc', 'val_pr_auc', 'ppv', 'p_ppv']
    ratio_df = merged_df[['Model', 'Fold']].copy()
    for col in ratio_columns:
        ratio_df[col] = merged_df[f'{col}_128'] / merged_df[f'{col}_64']

    # stratified cross-validation results epochs comparison for DELVAEFormer (64 vs 32)
    merged_df = delvaeformer_stratcv_64_df.merge(delvaeformer_stratcv_32_df, on=['Model', 'Fold'], suffixes=('_64', '_32'))
    ratio_columns = ['val_roc_auc', 'val_pr_auc', 'ppv', 'p_ppv']
    ratio_df = merged_df[['Model', 'Fold']].copy()
    for col in ratio_columns:
        ratio_df[col] = merged_df[f'{col}_64'] / merged_df[f'{col}_32']

    # stratified cross-validation results epochs comparison for DELVAEFormer (32 vs 25)
    merged_df = delvaeformer_stratcv_32_df.merge(delvaeformer_stratcv_25_df, on=['Model', 'Fold'], suffixes=('_32', '_25'))
    ratio_columns = ['val_roc_auc', 'val_pr_auc', 'ppv', 'p_ppv']
    ratio_df = merged_df[['Model', 'Fold']].copy()
    for col in ratio_columns:
        ratio_df[col] = merged_df[f'{col}_32'] / merged_df[f'{col}_25']

    # stratified cross-validation results epochs comparison for DELVAEFormer (25 vs 32)
    merged_df = delvaeformer_stratcv_25_df.merge(delvaeformer_stratcv_32_df, on=['Model', 'Fold'], suffixes=('_25', '_32'))
    ratio_columns = ['val_roc_auc', 'val_pr_auc', 'ppv', 'p_ppv']
    ratio_df = merged_df[['Model', 'Fold']].copy()
    for col in ratio_columns:
        ratio_df[col] = merged_df[f'{col}_25'] / merged_df[f'{col}_32']



    # HiPreDELFormer 32 epochs is best in stratified cross-validation

    # stratified cross-validation results epochs comparison for HiPreDELFormer (128 vs 64)
    merged_df = hipredelformer_stratcv_128_df.merge(hipredelformer_stratcv_64_df, on=['Model', 'Fold'], suffixes=('_128', '_64'))
    ratio_columns = ['val_roc_auc', 'val_pr_auc', 'ppv', 'p_ppv']
    ratio_df = merged_df[['Model', 'Fold']].copy()
    for col in ratio_columns:
        ratio_df[col] = merged_df[f'{col}_128'] / merged_df[f'{col}_64']
    
    # stratified cross-validation results epochs comparison for HiPreDELFormer (64 vs 32)
    merged_df = hipredelformer_stratcv_64_df.merge(hipredelformer_stratcv_32_df, on=['Model', 'Fold'], suffixes=('_64', '_32'))
    ratio_columns = ['val_roc_auc', 'val_pr_auc', 'ppv', 'p_ppv']
    ratio_df = merged_df[['Model', 'Fold']].copy()
    for col in ratio_columns:
        ratio_df[col] = merged_df[f'{col}_64'] / merged_df[f'{col}_32']

    # stratified cross-validation results epochs comparison for HiPreDELFormer (32 vs 25)
    merged_df = hipredelformer_stratcv_32_df.merge(hipredelformer_stratcv_25_df, on=['Model', 'Fold'], suffixes=('_32', '_25'))
    ratio_columns = ['val_roc_auc', 'val_pr_auc', 'ppv', 'p_ppv']
    ratio_df = merged_df[['Model', 'Fold']].copy()
    for col in ratio_columns:
        ratio_df[col] = merged_df[f'{col}_32'] / merged_df[f'{col}_25']



    # stratified cross-validation results model comparison
    merged_df = delvaeformer_stratcv_32_df.merge(hipredelformer_stratcv_32_df, on=['Fold'], suffixes=('_delvaeformer', '_hipredelformer'))
    ratio_columns = ['val_roc_auc', 'val_pr_auc', 'ppv', 'p_ppv']
    ratio_df = merged_df[['Fold']].copy()
    for col in ratio_columns:
        ratio_df[col] = merged_df[f'{col}_delvaeformer'] / merged_df[f'{col}_hipredelformer']

    # held out cluster cross-validation results model comparison
    merged_df = delvaeformer_cv_25_df.merge(hipredelformer_cv_32_df, on=['Fold'], suffixes=('_delvaeformer', '_hipredelformer'))
    ratio_columns = ['val_roc_auc', 'val_pr_auc', 'ppv', 'p_ppv']
    ratio_df = merged_df[['Fold']].copy()
    for col in ratio_columns:
        ratio_df[col] = merged_df[f'{col}_delvaeformer'] / merged_df[f'{col}_hipredelformer']

    