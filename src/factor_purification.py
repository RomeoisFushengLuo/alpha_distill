# src/factor_purification.py
import numpy as np
import pandas as pd
from typing import Optional

def extract_residual_cross_sectional(
    df: pd.DataFrame, 
    target_factor: str, 
    core_factors: list
) -> pd.Series:
    """
    Extract the orthogonal residual of a target factor against a pool of core factors.
    (Gram-Schmidt process step)
    
    :param df: MultiIndex DataFrame (date, asset_id).
    :param target_factor: The factor to be orthogonalized.
    :param core_factors: The list of existing core factors.
    :return: Series of the residual factor.
    """
    residuals = pd.Series(index=df.index, dtype=float)
    
    for date, cs in df.groupby(level=0):
        cs_clean = cs[[target_factor] + core_factors].dropna()
        if cs_clean.empty:
            continue
            
        Y = cs_clean[target_factor]
        X = cs_clean[core_factors]
        # In a strict pipeline, X is usually already demeaned/standardized.
        
        # Vectorized OLS projection calculation: residual = Y - X * (X^T X)^-1 X^T Y
        # Using np.linalg.lstsq for computational efficiency and stability (O(N))
        beta, _, _, _ = np.linalg.lstsq(X, Y, rcond=None)
        res = Y - X.dot(beta)
        
        residuals.loc[res.index] = res
        
    return residuals

def symmetric_orthogonalization(
    df: pd.DataFrame, 
    factor_cols: list
) -> pd.DataFrame:
    """
    Perform Symmetric Orthogonalization on a group of factors to eliminate multicollinearity
    while preserving the maximum similarity to the original factors (order-independent).
    Math: S = F * (F^T * F)^(-1/2)
    
    :param df: MultiIndex DataFrame (date, asset_id).
    :param factor_cols: List of factors to orthogonalize simultaneously.
    :return: DataFrame of symmetrically orthogonalized factors.
    """
    ortho_df = pd.DataFrame(index=df.index, columns=factor_cols, dtype=float)
    
    for date, cs in df.groupby(level=0):
        F = cs[factor_cols].dropna()
        if F.empty:
            continue
            
        F_mat = F.values
        # Calculate overlap matrix M = F^T * F
        M = np.dot(F_mat.T, F_mat)
        
        # Eigenvalue decomposition: M = U * D * U^T
        eigenvalues, U = np.linalg.eigh(M)
        
        # D^(-1/2)
        D_inv_sqrt = np.diag(1.0 / np.sqrt(np.maximum(eigenvalues, 1e-8)))
        
        # Transformation matrix: W = U * D^(-1/2) * U^T
        W = np.dot(U, np.dot(D_inv_sqrt, U.T))
        
        # Orthogonalized factors: S = F * W
        S_mat = np.dot(F_mat, W)
        
        ortho_df.loc[F.index, factor_cols] = S_mat
        
    return ortho_df