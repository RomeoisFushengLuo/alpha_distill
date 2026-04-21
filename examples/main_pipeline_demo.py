# examples/main_pipeline_demo.py

import sys
import os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

# Ensure the src modules can be imported correctly (assuming execution from repo root)
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.factor_purification import extract_residual_cross_sectional
from src.fmb_regression import run_fama_macbeth
from src.weight_optimizer import optimize_weights_with_bootstrap

def simulate_market_data(n_dates=60, n_assets=500, seed=42):
    """
    Simulate factor and return panel data with multicollinearity and noise.
    """
    print(">>> Generating simulated market data...")
    np.random.seed(seed)
    
    dates = pd.date_range(start='2020-01-01', periods=n_dates, freq='M')
    assets = [f'TICKER_{i:04d}' for i in range(n_assets)]
    
    # Construct MultiIndex
    multi_idx = pd.MultiIndex.from_product([dates, assets], names=['date', 'asset_id'])
    df = pd.DataFrame(index=multi_idx)
    
    # 1. Generate the true underlying driving signal (Hidden Alpha)
    hidden_alpha = np.random.randn(n_dates * n_assets)
    
    # 2. Generate candidate factors (creating severe multicollinearity)
    # Factor_A and Factor_B are highly correlated, both containing hidden_alpha information
    df['Factor_A'] = hidden_alpha + np.random.randn(n_dates * n_assets) * 0.5
    df['Factor_B'] = df['Factor_A'] * 0.8 + np.random.randn(n_dates * n_assets) * 0.5
    
    # Factor_C is an independent effective factor
    df['Factor_C'] = np.random.randn(n_dates * n_assets)
    
    # Factor_D is pure noise (no predictive power)
    df['Factor_D'] = np.random.randn(n_dates * n_assets)
    
    # 3. Generate forward returns
    # Returns are driven by Hidden Alpha and Factor_C, plus significant market noise
    market_noise = np.random.randn(n_dates * n_assets) * 3.0
    df['Forward_Return'] = hidden_alpha * 0.05 + df['Factor_C'] * 0.03 + market_noise
    
    return df

def calculate_ic_series(df: pd.DataFrame, factor_cols: list, return_col: str) -> pd.DataFrame:
    """
    Calculate historical Rank IC series for given factors.
    """
    ic_records = []
    for date, cs in df.groupby(level=0):
        cs_clean = cs[[return_col] + factor_cols].dropna()
        if cs_clean.empty:
            continue
            
        ic_dict = {'date': date}
        for f in factor_cols:
            # Use Spearman rank correlation to calculate Rank IC
            ic, _ = spearmanr(cs_clean[f], cs_clean[return_col])
            ic_dict[f] = ic
        ic_records.append(ic_dict)
        
    ic_df = pd.DataFrame(ic_records).set_index('date')
    return ic_df

if __name__ == "__main__":
    print("="*60)
    print("Alpha Factor Purification & Optimization Pipeline Demo")
    print("="*60)

    # 1. Initialize data
    df_market = simulate_market_data(n_dates=36, n_assets=300)
    candidate_pool = ['Factor_A', 'Factor_B', 'Factor_C', 'Factor_D']
    core_pool = []
    
    print("\n[Phase 1] Candidate Factor Pool:", candidate_pool)
    print("-" * 60)
    
    # 2. Forward Stepwise Purification
    iteration = 1
    while candidate_pool:
        print(f"\n>>> Starting iteration {iteration} screening...")
        best_factor = None
        best_t_stat = 0.0
        
        # Temporarily store testing results of all candidates in this round
        round_results = []
        
        for candidate in candidate_pool:
            # A. Orthogonalization: Extract residual incremental information
            if not core_pool:
                df_market['Residual_Temp'] = df_market[candidate]
            else:
                df_market['Residual_Temp'] = extract_residual_cross_sectional(
                    df_market, target_factor=candidate, core_factors=core_pool
                )
            
            # B. Fama-MacBeth significance testing
            fmb_res = run_fama_macbeth(
                df_market, 
                return_col='Forward_Return', 
                factor_cols=['Residual_Temp']
            )
            
            if fmb_res.empty:
                continue
                
            t_stat = np.abs(fmb_res.loc['Residual_Temp', 't_stat'])
            p_val = fmb_res.loc['Residual_Temp', 'p_value']
            
            round_results.append({
                'factor': candidate,
                't_stat': t_stat,
                'p_value': p_val
            })
            
            # C. Select the most significant incremental factor (using absolute t-stat as the criterion)
            if p_val < 0.05 and t_stat > best_t_stat:
                best_t_stat = t_stat
                best_factor = candidate
                
        # Print the results of all factors in this round
        results_df = pd.DataFrame(round_results).set_index('factor').sort_values(by='t_stat', ascending=False)
        print("Incremental Residual Significance Test Results for this round:")
        print(results_df.to_string(formatters={'t_stat': '{:.2f}'.format, 'p_value': '{:.4f}'.format}))
        
        # Termination condition: No factor provides significant incremental information
        if best_factor is None:
            print("\n>>> No more significant incremental factors. Purification process terminated.")
            break
            
        print(f"*** [{best_factor}] provides the maximum significant incremental information. Adding to the core pool. ***")
        core_pool.append(best_factor)
        candidate_pool.remove(best_factor)
        
        # Orthogonalize the selected factor and solidify it in the dataset for the next round's basis
        if len(core_pool) == 1:
            df_market[f'{best_factor}_Orth'] = df_market[best_factor]
        else:
            df_market[f'{best_factor}_Orth'] = extract_residual_cross_sectional(
                df_market, target_factor=best_factor, core_factors=core_pool[:-1]
            )
            
        iteration += 1

    print("\n" + "="*60)
    print(f"[Phase 2] Factor purification complete. Final Core Factor Pool: {core_pool}")
    print("="*60)

    # 3. Weight Optimization
    if not core_pool:
        print("Failed to filter out any effective factors.")
        sys.exit()
        
    print("\n>>> Starting factor weight optimization (Ledoit-Wolf Shrinkage + Bootstrap)...")
    
    # Extract column names of the orthogonalized core factors
    orth_core_cols = [f'{f}_Orth' for f in core_pool]
    
    # Calculate historical IC series of core factors
    ic_panel = calculate_ic_series(df_market, factor_cols=orth_core_cols, return_col='Forward_Return')
    
    # Run optimizer with Bootstrap and Covariance Shrinkage
    optimal_weights = optimize_weights_with_bootstrap(
        ic_panel, 
        n_iterations=500, 
        sample_fraction=0.8, 
        seed=1024
    )
    
    print("\n>>> Final Composite Alpha Factor Optimal Weight Distribution (Maximized IC_IR):")
    # Clean up index names for better output formatting
    optimal_weights.index = core_pool
    # Using format method compatible with modern Pandas
    formatted_weights = optimal_weights.to_frame(name='Weight').applymap(lambda x: f'{x:.2%}')
    print(formatted_weights)
    
    print("\nPipeline demonstration successfully completed!")