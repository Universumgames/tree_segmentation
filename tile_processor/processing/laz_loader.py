from pathlib import Path
from typing import Union
import laspy
import numpy as np
import cv2


def load_and_normalize_laz(laz_path: Union[str, Path], resolution: float = 0.1) -> np.ndarray:
    """
    Load a LAZ file and return a normalized heightmap image.

    Args:
        laz_path: Path to the LAZ file (str or Path)
        resolution: Grid resolution in meters (default: 0.1)

    Returns:
        Normalized heightmap as uint8 image with color mapping (cv2.COLORMAP_VIRIDIS)
    """
    laz_path = Path(laz_path)

    # Read LAZ file
    las = laspy.read(laz_path)
    x, y, z = las.x, las.y, las.z

    # Create pixel grid based on resolution
    x_min, y_min = x.min(), y.min()
    xi = ((x - x_min) / resolution).astype(np.int32)
    yi = ((y - y_min) / resolution).astype(np.int32)

    width = xi.max() + 1
    height = yi.max() + 1

    # Average z values per pixel
    sum_img = np.zeros((height, width), dtype=np.float32)
    count_img = np.zeros((height, width), dtype=np.int32)

    for i in range(len(z)):
        sum_img[yi[i], xi[i]] += z[i]
        count_img[yi[i], xi[i]] += 1

    img = sum_img / np.maximum(count_img, 1)
    img[count_img == 0] = np.nan

    # Fill gaps with mean value
    img[np.isnan(img)] = np.nanmean(img)

    # Apply Gaussian blur for smoothing
    img = cv2.GaussianBlur(img, (7, 7), 0)

    # Robust normalization using percentiles
    p_low, p_high = np.percentile(img, [2, 98])
    img = np.clip(img, p_low, p_high)

    norm = ((img - p_low) / (p_high - p_low) * 255).astype(np.uint8)

    ## smooth image with 3x3 mask
    kernel = np.array([[1, 1, 1], [1, 1, 1], [1, 1, 1]], dtype=np.float32) / 9.0
    norm = cv2.filter2D(norm, -1, kernel)

    # Apply color map
    #color = cv2.applyColorMap(norm, cv2.COLORMAP_VIRIDIS)
    #color = cv2.flip(color, 0)

    return cv2.flip(norm, 0)

