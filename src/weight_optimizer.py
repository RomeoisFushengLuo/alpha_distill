# src/weight_optimizer.py
import numpy as np
import pandas as pd
from pypfopt import risk_models
import warnings

def optimize_factor_weights(
    ic_panel: pd.DataFrame, 
    use_shrinkage: bool = True
) -> pd.Series:
    """
    Calculate optimal factor weights maximizing IC_IR.
    
    :param ic_panel: DataFrame with dates as index and factor names as columns. Contains historical ICs.
    :param use_shrinkage: Boolean to apply Ledoit-Wolf shrinkage.
    :return: Series of optimal factor weights.
    """
    expected_ic = ic_panel.mean()
    
    if use_shrinkage:
        # Ledoit-Wolf Shrinkage to resolve covariance estimation error
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            S_cov = risk_models.CovarianceShrinkage(ic_panel).ledoit_wolf()
    else:
        # Traditional sample covariance (highly susceptible to noise if K approaches T)
        S_cov = ic_panel.cov().values

    # Solve for weights: w = Sigma^-1 * expected_IC
    # np.linalg.solve is numerically more stable than computing the inverse matrix directly
    unscaled_weights = np.linalg.solve(S_cov, expected_ic)
    
    # Normalize weights so the sum of absolute weights equals 1
    optimal_weights = unscaled_weights / np.sum(np.abs(unscaled_weights))
    
    return pd.Series(optimal_weights, index=ic_panel.columns)

def optimize_weights_with_bootstrap(
    ic_panel: pd.DataFrame, 
    n_iterations: int = 1000, 
    sample_fraction: float = 0.8,
    seed: int = 42
) -> pd.Series:
    """
    Apply Bootstrap resampling to smooth optimal weights and reduce the impact of historical extremes.
    
    :param ic_panel: DataFrame of historical ICs.
    :param n_iterations: Number of bootstrap resampling iterations.
    :param sample_fraction: Fraction of the dataset to sample in each iteration.
    :param seed: Random seed for reproducibility.
    :return: Series of smoothed optimal factor weights.
    """
    np.random.seed(seed)
    n_samples = int(len(ic_panel) * sample_fraction)
    weight_matrix = []
    
    for _ in range(n_iterations):
        # Sample with replacement
        sampled_ic = ic_panel.sample(n=n_samples, replace=True)
        
        try:
            weights = optimize_factor_weights(sampled_ic, use_shrinkage=True)
            weight_matrix.append(weights)
        except np.linalg.LinAlgError:
            # Skip iterations where the sampled matrix is perfectly singular
            continue
            
    if not weight_matrix:
        raise ValueError("Bootstrap optimization failed due to constant singular matrices.")
        
    # Average the weights across all valid bootstrap iterations
    weight_df = pd.DataFrame(weight_matrix)
    smoothed_weights = weight_df.mean()
    
    # Final normalization
    final_weights = smoothed_weights / np.sum(np.abs(smoothed_weights))
    
    return final_weights