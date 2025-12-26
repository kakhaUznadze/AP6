# Volume Estimation from Digital Image (AP#6 Problem 6.1)

## Overview
This project solves the "Compute volume from digital image" problem. It estimates the volume of an axially symmetric object (like a vase or bottle) from a single 2D image. The pipeline detects the object boundary, estimates the symmetry axis, extracts the radius profile, fits a parametric curve, and computes the volume of the surface of revolution.

## Key Features
- **Synthetic Data Generator**: Creates unique test images on the fly.
- **Robust Pipeline**: Canny edge detection, automatic axis estimation, spline fitting.
- **Sensitivity Experiments**: Analyzes how sampling and fitting methods affect the volume estimate.
- **Visualizations**: Full 3D reconstruction and profile analysis.

## Installation
1. Install Python 3.10+.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### 1. Default Run (Synthetic Image)
Runs the pipeline on a newly generated synthetic vase.
```bash
python src/run_all.py
```
To generate a distinct shape, provide a seed:
```bash
python src/run_all.py --seed 12345
```

### 2. Real Image
Process your own photo. Ensure the object is roughly vertical and on a contrasting background.
```bash
python src/run_all.py --image path/to/my_photo.png
```

### 3. Real Units
If you know the scale (pixels per unit, e.g., 50 px/cm):
```bash
python src/run_all.py --px_per_unit 50
```

## method Summary
1. **Preprocessing**: Grayscale conversion, Gaussian blur, and Segmentation (Simple or Otsu).
2. **Analysis**: 
   - **Edges**: Canny detector.
   - **Axis**: Median of horizontal midpoints.
   - **Profile**: Radius $r(y)$ calculated from contour width.
3. **Modeling**: 
   - $r(y)$ is fitted using Univariate Splines (smoothing) or Cubic Splines.
   - **Volume**: Integration via Composite Trapezoidal Rule ($V = \pi \int r^2 dy$).
4. **Output**: 3D Visualization and Volume Metric.

## Outputs
Files are saved in `outputs/`:
- `plots/1_edges_overlay.png`: Detected boundary.
- `plots/2_axis_and_profile.png`: Estimated axis and raw radius points.
- `plots/3_profile_fit_comparison.png`: Smooth curve fit overlay.
- `plots/4_reconstruction_3d.png`: The virtual 3D object.
- `plots/5_volume_experiments.png`: Stability analysis chart.
- `tables/results.csv`: Numerical results from sensitivity experiments.
