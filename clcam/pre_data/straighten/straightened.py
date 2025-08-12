import os
import glob
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import binary_fill_holes
from scipy.interpolate import BSpline
from elegant.worm_spline import pose_from_mask, to_worm_frame
from skimage.feature import graycomatrix, graycoprops
from skimage.util import img_as_ubyte


def load_mask(mask_path):
    """Load and process mask image into binary valid region"""
    try:
        mask_image = Image.open(mask_path).convert("L")  # Convert to grayscale
    except FileNotFoundError:
        print(f"Error: The mask file at {mask_path} was not found.")
        return None

    mask_image = np.array(mask_image)
    threshold = mask_image.mean()  # Simple global threshold
    mask = mask_image > threshold
    mask = binary_fill_holes(mask)
    return mask


def load_image(image_path):
    """Load original worm image"""
    try:
        image = Image.open(image_path).convert("L")  # Convert to grayscale
    except FileNotFoundError:
        print(f"Error: The worm image file at {image_path} was not found.")
        return None
    return np.array(image)


def test_pose_from_mask(mask):
    """Calculate centerline and width splines using pose_from_mask"""
    center_tck, width_tck = pose_from_mask(mask)
    return center_tck, width_tck


def calculate_max_curvature(center_tck, num_points=200, pixel_size=1.0):
    """
    Calculate maximum curvature based on arc-length reparameterization.
    pixel_size represents the actual length scale per pixel (e.g., 5 micrometers),
    default is 1 for no scaling.
    """
    if center_tck is None:
        return None

    knots, coefficients, degree = center_tck
    # Apply physical scale if provided
    coefficients = coefficients * pixel_size

    spline_x = BSpline(knots, coefficients[:, 0], degree)
    spline_y = BSpline(knots, coefficients[:, 1], degree)

    # Uniform sampling in original parameter space
    t_uniform = np.linspace(knots[0], knots[-1], num_points)
    x_vals = spline_x(t_uniform)
    y_vals = spline_y(t_uniform)

    # Calculate arc-length parameters
    dx_vals = np.diff(x_vals)
    dy_vals = np.diff(y_vals)
    segment_lengths = np.sqrt(dx_vals ** 2 + dy_vals ** 2)
    arc_length = np.insert(np.cumsum(segment_lengths), 0, 0.0)
    total_length = arc_length[-1]

    # Re-interpolate parameter t using arc-length
    s_new = np.linspace(0, total_length, num_points)
    t_new = np.interp(s_new, arc_length, t_uniform)

    # Calculate derivatives with respect to t and convert to derivatives with respect to arc-length s
    dx_dt = spline_x(t_new, 1)
    dy_dt = spline_y(t_new, 1)
    ddx_dt = spline_x(t_new, 2)
    ddy_dt = spline_y(t_new, 2)

    # dt/ds: approximate as average change due to nonlinear relationship between s_new and t_new
    dt_ds = (t_new[-1] - t_new[0]) / (s_new[-1] - s_new[0])

    dx_ds = dx_dt * dt_ds
    dy_ds = dy_dt * dt_ds
    ddx_ds = ddx_dt * (dt_ds ** 2)
    ddy_ds = ddy_dt * (dt_ds ** 2)

    denominator = dx_ds ** 2 + dy_ds ** 2
    stable_denominator = np.where(denominator > 1e-10, denominator, 1e-10)
    curvature = np.abs(dx_ds * ddy_ds - dy_ds * ddx_ds) / (stable_denominator ** 1.5)

    max_curvature = np.max(curvature)
    return max_curvature


def calculate_glcm_features_from_straightened(image):
    """
    Extract Gray-Level Co-occurrence Matrix (GLCM) features from straightened worm image:
    contrast, correlation, energy, and homogeneity

    :param image: Straightened worm image, 2D array
    :return: GLCM features: contrast, correlation, energy, homogeneity
    """
    # Check if input is a 2D array
    if len(image.shape) != 2:
        raise ValueError("Input image must be a 2-dimensional array.")

    # Extract worm region (assuming background is black)
    mask = image > 0  # Non-zero pixels are worm region
    worm_region = image * mask  # Preserve pixel values within mask, maintain 2D array

    # Convert to 8-bit unsigned integer
    worm_region = img_as_ubyte(worm_region)

    # Calculate GLCM considering different distances (1, 2) and angles (0, 45, 90, 135 degrees)
    glcm = graycomatrix(
        worm_region,
        distances=[1, 2],
        angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
        symmetric=True,
        normed=True
    )

    # Extract GLCM features: contrast, correlation, energy, homogeneity
    contrast = graycoprops(glcm, 'contrast').mean()
    correlation = graycoprops(glcm, 'correlation').mean()
    energy = graycoprops(glcm, 'energy').mean()
    homogeneity = graycoprops(glcm, 'homogeneity').mean()

    return contrast, correlation, energy, homogeneity


def test_to_worm_frame(worm_image, center_tck, width_tck, save_path, image_name):
    """Straighten worm image using to_worm_frame and save results, recording straightened dimensions"""
    if center_tck is None or width_tck is None:
        return None, None

    worm_frame_image = to_worm_frame(worm_image, center_tck, width_tck)
    worm_h, worm_w = worm_frame_image.shape

    os.makedirs(save_path, exist_ok=True)
    save_file = os.path.join(save_path, f"{image_name}_straightened.png")

    canvas_height, canvas_width = 1200, 400
    padded_canvas = np.zeros((canvas_height, canvas_width), dtype=np.float32)
    start_h = (canvas_height - worm_h) // 2
    start_w = (canvas_width - worm_w) // 2
    padded_canvas[start_h:start_h + worm_h, start_w:start_w + worm_w] = worm_frame_image

    normalized_canvas = (padded_canvas - padded_canvas.min()) / (padded_canvas.max() - padded_canvas.min())
    normalized_canvas = (normalized_canvas * 255).astype(np.uint8)

    Image.fromarray(normalized_canvas).save(save_file)
    return worm_frame_image, worm_w, worm_h


def save_to_csv(data, result_file):
    """Save data to CSV file"""
    df = pd.DataFrame([data])
    if os.path.exists(result_file):
        df.to_csv(result_file, mode="a", index=False, header=False)
    else:
        df.to_csv(result_file, index=False)


def process_batch(mask_dir, image_dir, save_path, result_file):
    """Batch process masks and images"""
    mask_files = sorted(glob.glob(os.path.join(mask_dir, "*.png")))
    image_files = sorted(glob.glob(os.path.join(image_dir, "*.png")))

    if len(mask_files) != len(image_files):
        print("Warning: The number of masks and images do not match!")
        return

    for mask_file, image_file in zip(mask_files, image_files):
        image_name = os.path.basename(image_file).split('.')[0]
        print(f"Processing: {image_name}")

        mask = load_mask(mask_file)
        if mask is None:
            continue

        worm_image = load_image(image_file)
        if worm_image is None:
            continue

        center_tck, width_tck = test_pose_from_mask(mask)
        max_curvature = calculate_max_curvature(center_tck)  # Calculate curvature using original image centerline

        # Straighten worm image and extract texture features
        worm_frame_image, worm_w, worm_h = test_to_worm_frame(worm_image, center_tck, width_tck, save_path, image_name)
        mean_contrast, mean_correlation, mean_energy, mean_homogeneity = calculate_glcm_features_from_straightened(
            worm_frame_image)

        data = {
            "Image_Name": image_name,
            "Max_Curvature": max_curvature,
            "Mean_Contrast": mean_contrast,
            "Mean_Correlation": mean_correlation,
            "Mean_Energy": mean_energy,
            "Mean_Homogeneity": mean_homogeneity,
            "Straightened_Width": worm_w,
            "Straightened_Height": worm_h,
        }
        save_to_csv(data, result_file)


def main():
    """Main function for batch processing worm morphology analysis"""
    # Configuration parameters
    config = {
        'mask_dir': "F:\\JMM\\lifespan\\day3\\valid\\short_seg",
        'image_dir': "F:\\JMM\\lifespan\\day3\\valid\\short_seg",
        'save_path': "F:\\JMM\\lifespan\\day3\\valid\\straighten",
        'result_filename': "worm_analysis_results.csv"
    }

    # Create output directory
    os.makedirs(config['save_path'], exist_ok=True)

    # Set result file path
    result_file = os.path.join(config['save_path'], config['result_filename'])

    print("Starting worm morphology analysis...")
    print(f"Input mask directory: {config['mask_dir']}")
    print(f"Input image directory: {config['image_dir']}")
    print(f"Output directory: {config['save_path']}")
    print(f"Results will be saved to: {result_file}")

    # Process batch
    process_batch(
        config['mask_dir'],
        config['image_dir'],
        config['save_path'],
        result_file
    )

    print("Worm morphology analysis completed!")


if __name__ == "__main__":
    main()