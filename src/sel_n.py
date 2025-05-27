#!/usr/bin/env python3

import pandas as pd
import numpy as np
from typing import List, Set
from collections import Counter


def add_selection_column(df, selected_ids, col_name='Sel'):
    """
    Add a 'Sel' column to df with 1 if RandomID is in selected_ids, 0 otherwise.
    
    Parameters:
    df (pd.DataFrame): DataFrame with 'RandomID' column
    selected_ids (list): List of selected RandomIDs
    
    Returns:
    pd.DataFrame: DataFrame with new 'Sel' column
    """
    df[col_name] = np.where(df['RandomID'].isin(selected_ids), 1, 0)
    return df


def sel_n(df: pd.DataFrame, n: int) -> List[str]:
    """
    Select n RandomIDs that optimize both binding probability and structural diversity.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with columns 'RandomID', 'Prediction', 'ClusterID'
    n : int
        Number of molecules to select
    
    Returns:
    --------
    List[str]
        List of selected RandomIDs
    """
    if n <= 0:
        return []
    
    if n >= len(df):
        return df['RandomID'].tolist()
    
    # Sort by score descending to prioritize high binders
    df_sorted = df.sort_values('Prediction', ascending=False).reset_index(drop=True)
    
    # Initialize selection
    selected_ids = []
    selected_clusters = set()
    
    # Phase 1: Greedy selection with cluster diversity bonus
    # This balances immediate score with cluster diversity
    remaining_df = df_sorted.copy()
    
    for i in range(n):
        if len(remaining_df) == 0:
            break
            
        # Calculate diversity bonus for each molecule
        diversity_bonus = np.zeros(len(remaining_df))
        
        for idx, (_, row) in enumerate(remaining_df.iterrows()):
            cluster_id = row['ClusterID']
            
            # Bonus for being from a new cluster
            if cluster_id not in selected_clusters:
                # Higher bonus early in selection, diminishing as we select more
                diversity_bonus[idx] = 0.2 * (1 - i / n)
            else:
                # Small penalty for being from an already selected cluster
                diversity_bonus[idx] = -0.1 * (1 - i / n)
        
        # Combined score: original score + diversity bonus
        combined_scores = remaining_df['Prediction'].values + diversity_bonus
        
        # Select molecule with highest combined score
        best_idx = np.argmax(combined_scores)
        selected_row = remaining_df.iloc[best_idx]
        
        selected_ids.append(selected_row['RandomID'])
        selected_clusters.add(selected_row['ClusterID'])
        
        # Remove selected molecule from remaining set
        remaining_df = remaining_df.drop(remaining_df.index[best_idx]).reset_index(drop=True)
    
    # Phase 2: Local optimization (swap-based improvement)
    # Try to improve the selection by swapping molecules
    max_iterations = min(50, n * 2)  # Limit iterations for large n
    
    for iteration in range(max_iterations):
        improved = False
        current_score = calculate_objective_score(df, selected_ids)
        
        # Try swapping each selected molecule with unselected ones
        for i, selected_id in enumerate(selected_ids):
            # Get unselected molecules
            unselected_df = df[~df['RandomID'].isin(selected_ids)]
            
            if len(unselected_df) == 0:
                continue
                
            # Try a sample of unselected molecules (for efficiency)
            sample_size = min(100, len(unselected_df))
            unselected_sample = unselected_df.sample(n=sample_size, random_state=42+iteration)
            
            for _, candidate_row in unselected_sample.iterrows():
                # Create new selection by swapping
                new_selection = selected_ids.copy()
                new_selection[i] = candidate_row['RandomID']
                
                new_score = calculate_objective_score(df, new_selection)
                
                # If improvement found, make the swap
                if new_score > current_score:
                    selected_ids = new_selection
                    current_score = new_score
                    improved = True
                    break
            
            if improved:
                break
        
        # If no improvement found, stop optimization
        if not improved:
            break
    
    return selected_ids

def calculate_objective_score(df: pd.DataFrame, selected_ids: List[str]) -> float:
    """
    Calculate the objective score combining binding probability and diversity.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Original dataframe
    selected_ids : List[str]
        List of selected RandomIDs
    
    Returns:
    --------
    float
        Objective score (higher is better)
    """
    if not selected_ids:
        return 0.0
    
    selected_df = df[df['RandomID'].isin(selected_ids)]
    
    # Prediction component: average binding probability
    avg_score = selected_df['Prediction'].mean()
    
    # Diversity component: number of unique clusters
    unique_clusters = selected_df['ClusterID'].nunique()
    max_possible_clusters = min(len(selected_ids), df['ClusterID'].nunique())
    diversity_ratio = unique_clusters / max_possible_clusters
    
    # Combined objective (weighted sum)
    # Weight can be adjusted based on relative importance
    score_weight = 0.7
    diversity_weight = 0.3
    
    objective_score = score_weight * avg_score + diversity_weight * diversity_ratio
    
    return objective_score

# Alternative implementation using a more sophisticated approach
def sel_n_advanced(df: pd.DataFrame, n: int, score_weight: float = 0.7) -> List[str]:
    """
    Advanced version with configurable score/diversity weighting and better optimization.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with columns 'RandomID', 'Prediction', 'ClusterID'
    n : int
        Number of molecules to select
    score_weight : float, default=0.7
        Weight for binding score vs diversity (0.0 = only diversity, 1.0 = only score)
    
    Returns:
    --------
    List[str]
        List of selected RandomIDs
    """
    if n <= 0:
        return []
    
    if n >= len(df):
        return df['RandomID'].tolist()
    
    diversity_weight = 1.0 - score_weight
    
    # Get cluster statistics
    cluster_stats = df.groupby('ClusterID').agg({
        'Prediction': ['mean', 'max', 'count'],
        'RandomID': 'first'
    }).reset_index()
    
    cluster_stats.columns = ['ClusterID', 'mean_score', 'max_score', 'cluster_size', 'sample_id']
    
    # Phase 1: Select best molecule from top clusters
    # This ensures we get good diversity early
    n_clusters = min(n, len(cluster_stats))
    top_clusters = cluster_stats.nlargest(n_clusters, 'max_score')
    
    selected_ids = []
    used_clusters = set()
    
    # Select best molecule from each top cluster
    for _, cluster_row in top_clusters.iterrows():
        cluster_id = cluster_row['ClusterID']
        cluster_molecules = df[df['ClusterID'] == cluster_id]
        best_molecule = cluster_molecules.loc[cluster_molecules['Prediction'].idxmax()]
        
        selected_ids.append(best_molecule['RandomID'])
        used_clusters.add(cluster_id)
        
        if len(selected_ids) >= n:
            break
    
    # Phase 2: Fill remaining slots with best available molecules
    remaining_needed = n - len(selected_ids)
    
    if remaining_needed > 0:
        # Get remaining molecules not yet selected
        remaining_df = df[~df['RandomID'].isin(selected_ids)]
        
        # Sort by score and add diversity bonus
        remaining_df = remaining_df.copy()
        remaining_df['diversity_bonus'] = remaining_df['ClusterID'].apply(
            lambda x: 0.1 if x not in used_clusters else 0.0
        )
        remaining_df['combined_score'] = (
            score_weight * remaining_df['Prediction'] + 
            diversity_weight * remaining_df['diversity_bonus']
        )
        
        # Select top remaining molecules
        top_remaining = remaining_df.nlargest(remaining_needed, 'combined_score')
        selected_ids.extend(top_remaining['RandomID'].tolist())
    
    return selected_ids[:n]  # Ensure we return exactly n molecules


def sel_n_variant(df, n):
    """
    Select n RandomIDs from a DataFrame, maximizing binding probability (Score)
    and structural heterogeneity (diverse ClusterIDs).
    
    Parameters:
    df (pd.DataFrame): DataFrame with columns 'RandomID', 'Score', 'ClusterID'
    n (int): Number of RandomIDs to select
    
    Returns:
    list: List of n selected RandomIDs
    """
    # Input validation
    if not isinstance(df, pd.DataFrame):
        raise ValueError("Input df must be a pandas DataFrame")
    if not all(col in df.columns for col in ['RandomID', 'Score', 'ClusterID']):
        raise ValueError("DataFrame must contain 'RandomID', 'Score', 'ClusterID' columns")
    if not isinstance(n, int) or n <= 0:
        raise ValueError("n must be a positive integer")
    if n > len(df):
        raise ValueError(f"n ({n}) cannot be greater than DataFrame size ({len(df)})")
    
    # Copy DataFrame to avoid modifying the original
    df = df.copy()
    
    # Sort by Score in descending order
    df = df.sort_values(by='Score', ascending=False)
    
    # Initialize selected RandomIDs and cluster counts
    selected_ids = []
    cluster_counts = Counter()
    
    # Available rows
    available = df.copy()
    
    while len(selected_ids) < n:
        # If no rows are available, break (shouldn't happen due to validation)
        if available.empty:
            break
            
        # Compute diversity penalty for each row
        penalties = []
        for idx, row in available.iterrows():
            cluster = row['ClusterID']
            # Penalty increases with the number of times the cluster is already selected
            penalty = cluster_counts[cluster] / (len(selected_ids) + 1)
            # Combine score and penalty (normalize penalty impact)
            adjusted_score = row['Score'] - 0.5 * penalty
            penalties.append((idx, adjusted_score))
        
        # Select the row with the highest adjusted score
        penalties.sort(key=lambda x: x[1], reverse=True)
        best_idx, _ = penalties[0]
        
        # Add the selected RandomID and update cluster counts
        selected_id = available.loc[best_idx, 'RandomID']
        selected_cluster = available.loc[best_idx, 'ClusterID']
        selected_ids.append(selected_id)
        cluster_counts[selected_cluster] += 1
        
        # Remove the selected row from available
        available = available.drop(best_idx)
    
    return selected_ids