import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np
import os

def plot_edges_overlay(image_gray, edges, contour, output_path):
    plt.figure(figsize=(10, 5))
    
    plt.subplot(1, 2, 1)
    plt.imshow(image_gray, cmap='gray')
    plt.title("Original (Gray)")
    plt.axis('off')
    
    plt.subplot(1, 2, 2)
    plt.imshow(edges, cmap='gray')
    # Overlay contour
    pts = contour.reshape(-1, 2)
    plt.plot(pts[:, 0], pts[:, 1], 'r-', linewidth=1)
    plt.title("Edges & Main Contour")
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()

def plot_axis_and_profile(image_gray, axis_x, y_points, r_points, output_path):
    plt.figure(figsize=(10, 5))
    
    plt.subplot(1, 2, 1)
    plt.imshow(image_gray, cmap='gray')
    plt.axvline(x=axis_x, color='r', linestyle='--', linewidth=1)
    plt.title(f"Symmetry Axis (x={axis_x:.1f})")
    plt.axis('off')
    
    plt.subplot(1, 2, 2)
    # Plot profile: y is vertical, r is horizontal
    # We flipped y in profile extraction to be "height from bottom"
    # standard plot: x=radius, y=height
    plt.plot(r_points, y_points, 'b.', markersize=2, label='Extracted Points')
    plt.xlabel('Radius (pixels)')
    plt.ylabel('Height (pixels)')
    plt.title('Extracted Profile r(y)')
    plt.grid(True)
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()

def plot_fit_comparison(y_data, r_data, fit_dict, output_path):
    """
    fit_dict: { 'Method Name': r_fitted_array }
    """
    plt.figure(figsize=(6, 8))
    plt.plot(r_data, y_data, 'k.', markersize=2, alpha=0.3, label='Raw Data')
    
    colors = ['r', 'g', 'b', 'orange']
    for i, (name, r_fit) in enumerate(fit_dict.items()):
        c = colors[i % len(colors)]
        plt.plot(r_fit, y_data, color=c, linewidth=2, label=name)
        
    plt.xlabel('Radius')
    plt.ylabel('Height')
    plt.title('Profile Fit Comparison')
    plt.legend()
    plt.grid(True)
    plt.savefig(output_path)
    plt.close()

def plot_3d_reconstruction(x, y, z, output_path):
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # Plot surface, simple color map
    surf = ax.plot_surface(x, z, y, cmap='viridis', edgecolor='none', alpha=0.9)
    # Note: Axes are ordered (x, z, y) to make Y vertical in the plot roughly
    # Traditionally Z is up in 3D plots, so we mapped y(height) to z_plot argument?
    # Matplotlib 3D: (x, y, z). If we want object standing up, we map:
    # Model X -> Plot X
    # Model Z -> Plot Y
    # Model Y -> Plot Z (Height)
    
    ax.set_xlabel('X')
    ax.set_ylabel('Z')
    ax.set_zlabel('Y (Height)')
    ax.set_title('3D Reconstruction')
    
    # Set equal aspect ratio for realistic proportions
    # Matplotlib 3D doesn't handle aspect ratio strictly automatically
    # Simple hack: create a max bounding box
    max_range = np.array([x.max()-x.min(), y.max()-y.min(), z.max()-z.min()]).max() / 2.0
    mid_x = (x.max()+x.min()) * 0.5
    mid_y = (y.max()+y.min()) * 0.5
    mid_z = (z.max()+z.min()) * 0.5
    
    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_z - max_range, mid_z + max_range) # Y (depth)
    ax.set_zlim(mid_y - max_range, mid_y + max_range) # Z (height) in plot coords
    
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()

def plot_volume_experiments(df, output_path):
    # Bar plot of volume for different Methods
    # Group by 'method' and 'downsample'
    
    # Just a simple aggregation visualization
    methods = df['method'].unique()
    
    plt.figure(figsize=(10, 6))
    
    # Plot volume variation
    # Let's just plot all run indices vs volume
    x = range(len(df))
    plt.bar(x, df['volume'], tick_label=df['method'] + "\n" + df['downsample'])
    plt.xticks(rotation=45, ha='right')
    plt.ylabel('Volume')
    plt.title('Volume Estimates across Experiments')
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
