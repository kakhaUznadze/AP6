import cv2
import numpy as np

def detect_edges(mask, low_threshold=50, high_threshold=150):
    """
    Applies Canny edge detector to the binary mask.
    Returns the edge map and the largest external contour.
    """
    # Canny on the mask gives the boundary
    edges = cv2.Canny(mask, low_threshold, high_threshold)
    
    # Find contours
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        raise ValueError("No contours found in the image.")
        
    # Assume the largest contour is the object
    largest_contour = max(contours, key=cv2.contourArea)
    
    return edges, largest_contour
