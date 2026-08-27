from __future__ import annotations

import cv2 as cv
import numpy as np


def stretch_to_uint8(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        image = image[:, :, np.newaxis]

    stretched = np.empty_like(image, dtype=np.float32)
    for channel in range(image.shape[2]):
        band = image[:, :, channel].astype(np.float32)
        lower, upper = np.percentile(band, (2, 98))
        if upper <= lower:
            stretched[:, :, channel] = 0
            continue
        stretched[:, :, channel] = np.clip((band - lower) / (upper - lower), 0, 1)

    result = (stretched * 255).astype("uint8")
    return result[:, :, 0] if result.shape[2] == 1 else result


def write_image(path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv.imwrite(str(path), image):
        raise IOError(f"Could not write image to {path}.")

def adjust_saturation(image_hsv, saturation_factor):
    """
    Adjust saturation of an HSV image.

    Args:
        image_hsv: Image in HSV color space
        saturation_factor: Saturation multiplier (0-200, where 100 is original)

    Returns:
        Adjusted HSV image
    """
    adjusted = image_hsv.copy().astype(np.float32)
    adjusted[:, :, 1] = adjusted[:, :, 1] * (saturation_factor / 100.0)
    adjusted[:, :, 1] = np.clip(adjusted[:, :, 1], 0, 255)
    return adjusted.astype(np.uint8)