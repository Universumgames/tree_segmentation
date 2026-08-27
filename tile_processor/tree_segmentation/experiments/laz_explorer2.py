import argparse
import os
from pathlib import Path

import cv2
import numpy as np

from tile_processor.processing.laz_loader import load_and_normalize_laz


def run_explorer(laz_path: Path) -> None:
    """Run the interactive LIDAR explorer for the given LAZ file."""
    if not laz_path.exists():
        raise FileNotFoundError(f"LAZ file not found: {laz_path}")

    # Load LIDAR data (normalized uint8 heights) and prepare display image
    laz = load_and_normalize_laz(laz_path)

    img = cv2.GaussianBlur(laz, (5,5 ), 0)

    # ----------------------------
    # 1. Gradient magnitude (Sobel)
    # ----------------------------
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)

    grad_mag = cv2.magnitude(gx, gy)
    grad_mag = cv2.normalize(grad_mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    # ----------------------------
    # 2. Laplacian (classic noise indicator)
    # ----------------------------
    lap = cv2.Laplacian(img, cv2.CV_32F, ksize=3)
    lap_abs = np.abs(lap)

    lap_norm = cv2.normalize(lap_abs, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    # ----------------------------
    # 3. Local standard deviation (true "noise map")
    # ----------------------------
    kernel_size = 7  # increase = smoother regions
    mean = cv2.blur(img.astype(np.float32), (kernel_size, kernel_size))
    sq_mean = cv2.blur((img.astype(np.float32) ** 2), (kernel_size, kernel_size))

    local_variance = sq_mean - mean ** 2
    local_std = np.sqrt(np.clip(local_variance, 0, None))

    noise_map = cv2.normalize(local_std, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    # ----------------------------
    # 4. Threshold noisy regions
    # ----------------------------
    _, noise_mask = cv2.threshold(noise_map, 120, 255, cv2.THRESH_BINARY)

    # ----------------------------
    # Show results
    # ----------------------------
    cv2.imshow("Original", img)
    cv2.imshow("Gradient Magnitude", grad_mag)
    cv2.imshow("Laplacian (Noise/Edges)", lap_norm)
    cv2.imshow("Local Noise Map", noise_map)
    cv2.imshow("Noisy Regions Mask", noise_mask)

    ## Save results
    os.mkdir("laz_explorer2") if not os.path.exists("laz_explorer2") else None
    cv2.imwrite("laz_explorer2/original.png", img)
    cv2.imwrite("laz_explorer2/gradient_magnitude.png", grad_mag)
    cv2.imwrite("laz_explorer2/laplacian.png", lap_norm)
    cv2.imwrite("laz_explorer2/local_noise_map.png", noise_map)
    cv2.imwrite("laz_explorer2/noise_mask.png", noise_mask)

    cv2.waitKey(0)
    cv2.destroyAllWindows()

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="LIDAR height grid interactive explorer")
    p.add_argument("--laz", type=Path, required=False, help="Path to LAZ file.")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    default = Path(__file__).parents[3] / "testdata" / "3dm_32_342_5676_1_nw.laz"
    laz_file = args.laz or default
    if not laz_file.exists():
        print(f"LAZ file not found: {laz_file}")
    else:
        run_explorer(laz_file)

