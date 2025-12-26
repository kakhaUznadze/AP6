import numpy as np
from scipy.interpolate import CubicSpline, UnivariateSpline

def fit_profile_curve(y_data, r_data, method='smoothing_spline', smoothing_factor=None):
    """
    Fits a profile curve r = f(y).
    Methods: 'cubic_spline' (interpolating), 'smoothing_spline'.
    Returns a callable function r_func(y).
    """
    
    if method == 'cubic_spline':
        cs = CubicSpline(y_data, r_data)
        return cs
        
    elif method == 'smoothing_spline':
        # If weights are needed, they can be added. Assuming equal weights.
        # s is the smoothing factor. If None, it's inferred (usually interpolates if s=0)
        # UnivariateSpline with s=None tries to strike a balance.
        # For this project, we might want explicit control.
        
        # Determine s if not provided. A small s means closer to interpolation.
        # A large s means more smoothing.
        if smoothing_factor is None:
            # Default heuristic or just let scipy decide (usually len(y))
            # Let's pick a visually pleasing default if not specified, e.g. len(y)*2
            smoothing_factor = len(y_data) * 2 
            
        us = UnivariateSpline(y_data, r_data, s=smoothing_factor)
        return us
        
    else:
        raise ValueError(f"Unknown fitting method: {method}")
