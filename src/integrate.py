import numpy as np

def trapezoidal_volume(y_vals, r_vals):
    """
    Computes volume using composite trapezoidal rule.
    V = pi * sum( (r_i^2 + r_{i+1}^2)/2 * (y_{i+1} - y_i) )
    """
    # Assuming y_vals are sorted
    dy = np.diff(y_vals)
    r_squared = r_vals ** 2
    avg_area = (r_squared[:-1] + r_squared[1:]) / 2.0
    
    volume = np.pi * np.sum(avg_area * dy)
    return volume

def simpson_volume(y_vals, r_vals):
    """
    Computes volume using Simpson's rule.
    Requires equally spaced intervals ideally, or uses composite formulation.
    For simplicity on non-uniform or potentially non-uniform grid, we can stick to
    scipy.integrate.simps, but the requirement says "your own implementation".
    
    We will implement standard Simpson's 1/3 rule.
    It expects odd number of points (even intervals).
    If even number of points, we handle the last interval with trapezoidal.
    """
    n = len(y_vals)
    if n < 3:
        return trapezoidal_volume(y_vals, r_vals)
    
    # Check if dy is roughly constant to apply standard Simpson
    # If not, Trapezoidal is safer. But let's assume we resampled uniformly for integration?
    # Actually, let's allow non-uniform by using the standard formula logic per pair of intervals?
    # No, Simpson is usually defined for equal steps. 
    # Let's enforce equal steps or fallback.
    
    # We will compute integral of f(y) = pi * r(y)^2
    f_vals = np.pi * (r_vals ** 2)
    dy = y_vals[1] - y_vals[0] # Assume distinct
    
    # Check uniformity
    dys = np.diff(y_vals)
    if not np.allclose(dys, dy, rtol=1e-2):
        # Fallback to Trapezoidal if grid is not uniform
        return trapezoidal_volume(y_vals, r_vals)

    volume = 0.0
    # Process pairs of intervals
    i = 0
    while i < n - 2:
        h = (y_vals[i+2] - y_vals[i]) / 2.0 # step size
        volume += (h/3.0) * (f_vals[i] + 4*f_vals[i+1] + f_vals[i+2])
        i += 2
        
    # If one interval remains
    if i == n - 2:
        # Trapezoidal for the last segment
        h = y_vals[n-1] - y_vals[n-2]
        volume += (h/2.0) * (f_vals[n-2] + f_vals[n-1])
        
    return volume
