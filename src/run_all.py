import argparse
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Import project modules
from src import generate_synthetic
from src import io_utils
from src import preprocess
from src import edges
from src import symmetry_axis
from src import profile
from src import fit_curve
from src import integrate
from src import reconstruct
from src import visualize
from src import experiments

def main():
    parser = argparse.ArgumentParser(description="Volume Estimation from Image (AP#6.1)")
    parser.add_argument('--image', type=str, help="Path to input image. If not provided, uses synthetic.")
    parser.add_argument('--seed', type=int, default=None, help="Seed for synthetic generation.")
    parser.add_argument('--px_per_unit', type=float, default=None, help="Scale: pixels per real unit (e.g., cm).")
    
    args = parser.parse_args()
    
    # Ensure output directories exist
    os.makedirs("outputs/plots", exist_ok=True)
    os.makedirs("outputs/tables", exist_ok=True)
    
    # 1. Input Acquisition
    if args.image:
        image_path = args.image
        is_synthetic = False
        print(f"Using real image: {image_path}")
    else:
        # Generate synthetic
        image_path = "inputs/generated_object.png"
        is_synthetic = True
        print(f"Generating synthetic image (seed={args.seed})...")
        img_syn = generate_synthetic.generate_vase_silhouette(args.seed)
        io_utils.save_image(image_path, img_syn)
        
    # 2. Preprocessing
    print("Preprocessing...")
    img = io_utils.load_image(image_path)
    img_gray = preprocess.to_grayscale(img)
    if is_synthetic:
        # Less blur needed for synthetic usually, but sticking to pipeline
        img_smooth = preprocess.apply_smoothing(img_gray, kernel_size=(3,3))
    else:
        img_smooth = preprocess.apply_smoothing(img_gray, kernel_size=(5,5))
        
    mask = preprocess.segment_object(img_smooth, is_synthetic=is_synthetic)
    
    # 3. Edge Detection
    print("Detecting edges...")
    edge_map, contour = edges.detect_edges(mask)
    visualize.plot_edges_overlay(img_gray, edge_map, contour, "outputs/plots/1_edges_overlay.png")
    
    # 4. Symmetry Axis
    print("Estimating symmetry axis...")
    axis_x, _ = symmetry_axis.estimate_symmetry_axis(contour, img.shape)
    
    # 5. Extract Profile
    print("Extracting profile...")
    y_raw, r_raw = profile.extract_radius_profile(contour, axis_x, img.shape)
    visualize.plot_axis_and_profile(img_gray, axis_x, y_raw, r_raw, "outputs/plots/2_axis_and_profile.png")
    
    # 6. Fit Curve (Primary Method for Reconstruction)
    # We use Smoothing Spline as the 'Main' method for visualization
    print("Fitting curve...")
    fit_func = fit_curve.fit_profile_curve(y_raw, r_raw, method='smoothing_spline')
    
    # Generate dense points for clean plotting/reconstruction
    y_dense = np.linspace(y_raw.min(), y_raw.max(), 200)
    r_dense = fit_func(y_dense)
    r_dense = np.maximum(r_dense, 0)
    
    # Comparison Plot
    # Shows Raw vs Fitted
    fit_dict = {'Smoothing Spline': r_dense}
    visualize.plot_fit_comparison(y_dense, r_dense, fit_dict, "outputs/plots/3_profile_fit_comparison.png")
    
    # 7. 3D Reconstruction
    print("Reconstructing 3D...")
    x_3d, y_3d, z_3d = reconstruct.generate_revolution_surface(y_dense, r_dense)
    visualize.plot_3d_reconstruction(x_3d, y_3d, z_3d, "outputs/plots/4_reconstruction_3d.png")
    
    # 8. Volume Calculation (Primary)
    vol_px = integrate.trapezoidal_volume(y_dense, r_dense)
    print(f"Calculated Volume (Primary): {vol_px:.2f} px^3")
    
    if args.px_per_unit:
        vol_real = vol_px / (args.px_per_unit ** 3)
        print(f"Calculated Volume (Real): {vol_real:.4f} unit^3")
        
    # 9. Experiments
    print("Running sensitivity experiments...")
    df_results = experiments.run_experiments(y_raw, r_raw)
    
    # Add scalar volume column if needed
    if args.px_per_unit:
        df_results['volume_real'] = df_results['volume'] / (args.px_per_unit ** 3)
        
    # Save CSV
    os.makedirs("outputs/tables", exist_ok=True)
    df_results.to_csv("outputs/tables/results.csv", index=False)
    print("Experiments saved to outputs/tables/results.csv")
    
    # Plot Experiment Summary
    visualize.plot_volume_experiments(df_results, "outputs/plots/5_volume_experiments.png")
    
    print("Done! Check outputs/ folder.")

if __name__ == "__main__":
    main()
