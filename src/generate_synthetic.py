import numpy as np
import cv2
import argparse
import os
from scipy.interpolate import CubicSpline

def generate_vase_silhouette(seed=None, width=400, height=600):
    """
    Generates a synthetic axially symmetric vase/bottle silhouette.
    Returns the image (black silhouette on white background).
    """
    if seed is not None:
        np.random.seed(seed)
    
    # Define control points for the profile (right side)
    # y coordinates (from top 0 to bottom height)
    num_points = 6
    y_points = np.linspace(50, height-50, num_points)
    
    # x coordinates (radius) - slightly randomized to create different shapes
    # ensure it looks like a vase: wider base, narrower neck, or variations
    min_radius = width // 10
    max_radius = width // 2.5
    
    x_points = np.random.randint(min_radius, max_radius, size=num_points)
    
    # Smooth the profile using CubicSpline
    cs = CubicSpline(y_points, x_points)
    
    # Generate dense points
    y_dense = np.linspace(50, height-50, height)
    x_dense = cs(y_dense)
    x_dense = np.clip(x_dense, min_radius, max_radius) # Keep within bounds
    
    # Create image
    img = np.ones((height, width), dtype=np.uint8) * 255
    center_x = width // 2
    
    pts = []
    # Right side
    for y, x in zip(y_dense, x_dense):
        pts.append([int(center_x + x), int(y)])
    
    # Bottom connection
    pts.append([int(center_x), int(height-50)])
    
    # Left side (symmetric)
    for y, x in zip(reversed(y_dense), reversed(x_dense)):
        pts.append([int(center_x - x), int(y)])
        
    pts = np.array(pts, np.int32)
    pts = pts.reshape((-1, 1, 2))
    
    # Draw filled polygon (black)
    cv2.fillPoly(img, [pts], 0)
    
    # Add a thin base line to ensure connectivity if needed, though fillPoly handles it.
    
    return img

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic vase image.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility")
    parser.add_argument("--output", type=str, default="inputs/generated_object.png", help="Output path")
    args = parser.parse_args()
    
    img = generate_vase_silhouette(args.seed)
    
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    cv2.imwrite(args.output, img)
    print(f"Generated synthetic image at {args.output} with seed {args.seed}")
