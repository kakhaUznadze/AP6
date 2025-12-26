import numpy as np

def extract_radius_profile(contour, axis_x, image_shape):
    """
    Extracts raw radius r(y) samples.
    Returns y (increasing upwards convention) and r.
    """
    height, width = image_shape[:2]
    
    # Draw filled contour to determine extents
    mask_c = np.zeros((height, width), dtype=np.uint8)
    import cv2
    cv2.drawContours(mask_c, [contour], -1, 255, -1)
    
    y_indices, x_indices = np.where(mask_c > 0)
    
    unique_ys = np.unique(y_indices)
    
    r_values = []
    valid_ys = []
    
    for y in unique_ys:
        row_xs = x_indices[y_indices == y]
        x_R = np.max(row_xs)
        # Radius is distance from axis to outer edge
        # We use the right edge convention, but effectively it's half-width
        # r = x_R - axis_x
        # To be safe against tilt, we can use half-width: (x_R - x_L) / 2
        x_L = np.min(row_xs)
        r = (x_R - x_L) / 2.0
        
        r_values.append(r)
        valid_ys.append(y)
        
    # Convert y to "height from bottom" convention (optional, or just invert image Y)
    # Image Y: 0 at top, H at bottom.
    # Physical Y: 0 at bottom, H at top.
    # Let's map Image Y to Physical Y: Y_phys = Height - Y_img
    
    y_phys = height - np.array(valid_ys)
    r_data = np.array(r_values)
    
    # Sort by y_phys ascending
    sort_idx = np.argsort(y_phys)
    y_phys = y_phys[sort_idx]
    r_data = r_data[sort_idx]
    
    return y_phys, r_data
