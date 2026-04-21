'''
Rolling Regression by date at the horizontal interface, 
and apply t-test to the return series
'''
# src/fmb_regression.py
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from typing import Tuple, List

def run_fama_macbeth(
    df: pd.DataFrame, 
    return_col: str, 
    factor_cols: List[str]
) -> pd.DataFrame:
    """
    Run Fama-MacBeth two-step regression to test factor significance.
    
    Expected input 'df' should have a MultiIndex: (date, asset_id).
    
    :param df: MultiIndex DataFrame containing returns and factors.
    :param return_col: Column name of the forward return (dependent variable).
    :param factor_cols: List of column names of the factors (independent variables).
    :return: DataFrame containing lambda means, t-stats, and p-values for each factor.
    """
    # Step 1: Cross-Sectional Regressions (Calculate lambda for each time t)
    lambdas = []
    
    # Group by the first level of the index (which should be 'date')
    for date, cross_section in df.groupby(level=0):
        # Drop NaNs to ensure regression runs smoothly
        cs_clean = cross_section[[return_col] + factor_cols].dropna()
        
        if cs_clean.empty or len(cs_clean) < len(factor_cols) + 2:
            continue
            
        Y = cs_clean[return_col]
        X = sm.add_constant(cs_clean[factor_cols])
        
        try:
            # OLS regression for time t
            model = sm.OLS(Y, X).fit()
            lambdas.append(model.params)
        except np.linalg.LinAlgError:
            # Handle singular matrix issues gracefully
            continue
            
    lambda_df = pd.DataFrame(lambdas)
    
    # Step 2: Time-Series Significance Testing (Calculate t-stats and p-values)
    results = []
    for col in lambda_df.columns:
        series = lambda_df[col].dropna()
        n = len(series)
        
        if n < 2:
            continue
            
        mean_lambda = series.mean()
        std_error = series.std() / np.sqrt(n)
        t_stat = mean_lambda / std_error if std_error != 0 else np.nan
        
        # Two-tailed t-test p-value
        p_val = stats.t.sf(np.abs(t_stat), df=n-1) * 2
        
        results.append({
            'Factor': col,
            'Lambda_Mean': mean_lambda,
            't_stat': t_stat,
            'p_value': p_val,
            'Significant_5%': p_val < 0.05
        })
        
    return pd.DataFrame(results).set_index('Factor')