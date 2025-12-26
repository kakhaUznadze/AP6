import numpy as np

def estimate_symmetry_axis(contour, image_shape):
    """
    Estimates the vertical symmetry axis x = x0.
    """
    height, width = image_shape[:2]
    
    # We will scan y-rows and find min and max x for the contour
    # Contour is shape (N, 1, 2) -> (x, y)
    pts = contour.reshape(-1, 2)
    
    # We need to act on the mask or filled polygon to be robust, 
    # but using contour points is faster if we just look for extents per Y.
    # Let's use a dense approach on the mask for robustness against complex contour shapes.
    
    # Draw contour on a blank mask to be sure
    mask_c = np.zeros((height, width), dtype=np.uint8)
    import cv2
    cv2.drawContours(mask_c, [contour], -1, 255, -1) # Filled
    
    midpoints = []
    
    # Find all y rows that have pixels
    y_indices, x_indices = np.where(mask_c > 0)
    
    if len(y_indices) == 0:
        raise ValueError("Contour is empty.")
        
    min_y, max_y = np.min(y_indices), np.max(y_indices)
    
    # For each row y, find x_left and x_right
    # This can be vectorized by finding min and max x for each unique y
    # But a loop over unique Ys is fine for this scale
    unique_ys = np.unique(y_indices)
    
    for y in unique_ys:
        row_xs = x_indices[y_indices == y]
        x_L = np.min(row_xs)
        x_R = np.max(row_xs)
        midpoints.append((x_L + x_R) / 2.0)
        
    # Robust estimator: Median of midpoints
    axis_x = np.median(midpoints)
    
    return axis_x, unique_ys
