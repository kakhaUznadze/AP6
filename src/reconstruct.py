import numpy as np

def generate_revolution_surface(y_vals, r_vals, num_angles=60):
    """
    Generates X, Y, Z coordinates for the surface of revolution.
    y_vals: 1D array of height coordinates
    r_vals: 1D array of radii corresponding to y_vals
    """
    theta = np.linspace(0, 2*np.pi, num_angles)
    theta_grid, y_grid = np.meshgrid(theta, y_vals)
    
    # Expand r to match meshgrid
    r_grid = np.tile(r_vals[:, np.newaxis], (1, num_angles))
    
    x_grid = r_grid * np.cos(theta_grid)
    z_grid = r_grid * np.sin(theta_grid)
    # y_grid is already set
    
    return x_grid, y_grid, z_grid
