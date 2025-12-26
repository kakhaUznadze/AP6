import numpy as np
import pandas as pd
import os
from src.fit_curve import fit_profile_curve
from src.integrate import trapezoidal_volume

def run_experiments(y_raw, r_raw):
    """
    Runs sensitivity experiments:
    1. Downsampling (All, Every 2nd, Every 4th)
    2. Fitting Method (CubicSpline, SmoothingSpline s=Small, SmoothingSpline s=Large)
    
    Returns a DataFrame with results.
    """
    
    results = []
    
    # Downsample options
    downsamples = {
        'All': 1,
        'Every-2nd': 2,
        'Every-4th': 4
    }
    
    # Fitting options
    # We will define them as tuples (name, method_key, param)
    fit_configs = [
        ('CubicSpline', 'cubic_spline', None),
        ('SmoothSpline_Tight', 'smoothing_spline', len(y_raw)),     # s ~ N
        ('SmoothSpline_Loose', 'smoothing_spline', len(y_raw) * 10) # s ~ 10N
    ]
    
    # Height range for integration (fixed capability)
    y_min, y_max = y_raw.min(), y_raw.max()
    y_eval = np.linspace(y_min, y_max, 1000) # Integration high-res grid
    
    for ds_name, step in downsamples.items():
        # Apply downsampling
        y_ds = y_raw[::step]
        r_ds = r_raw[::step]
        
        for fit_name, method, param in fit_configs:
            try:
                # Fit
                func = fit_profile_curve(y_ds, r_ds, method=method, smoothing_factor=param)
                
                # Evaluate on dense grid
                r_eval = func(y_eval)
                # Clip negative radius to 0 (physics constraint)
                r_eval = np.maximum(r_eval, 0)
                
                # Compute Volume
                vol = trapezoidal_volume(y_eval, r_eval)
                
                # Compute MAE against ORIGINAL raw data (y_raw, r_raw)
                # Evaluate fit at original y points
                r_pred_at_raw = func(y_raw)
                mae = np.mean(np.abs(r_raw - r_pred_at_raw))
                
                results.append({
                    'downsample': ds_name,
                    'method': fit_name,
                    'volume': vol,
                    'fit_mae': mae
                })
            except Exception as e:
                print(f"Experiment failed for {ds_name} - {fit_name}: {e}")
                
    return pd.DataFrame(results)
