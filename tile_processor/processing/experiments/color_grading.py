import sys

import numpy as np
import rasterio
import cv2

from tile_processor.processing.image_ops import adjust_saturation


def color_grading(dop_path):
    """
    Interactive color grading tool with saturation adjustment.
    """
    with rasterio.open(dop_path) as src:
        arr = src.read()  # shape: (bands, rows, cols)

    if arr.ndim != 3 or arr.shape[0] < 3:
        raise ValueError(f"DOP image must contain at least 3 bands (RGB). Got shape={arr.shape}")

    # Convert to H x W x C with channels in R,G,B order
    rgb = arr[:3].transpose(1, 2, 0).astype(np.uint8)

    # Convert BGR to HSV for saturation adjustment
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)

    # Scale down large images for display
    display_height = 800
    scale = display_height / hsv.shape[0]
    display_hsv = cv2.resize(hsv, (int(hsv.shape[1] * scale), display_height))

    # Initialize saturation factor
    saturation_factor = [100]

    def on_saturation_change(value):
        """Trackbar callback for saturation adjustment."""
        saturation_factor[0] = value
        # Adjust saturation
        adjusted_hsv = adjust_saturation(display_hsv, value)
        # Convert back to BGR for display
        adjusted_bgr = cv2.cvtColor(adjusted_hsv, cv2.COLOR_HSV2BGR)
        # Display the result
        cv2.imshow('Color Grading - Saturation Adjustment', adjusted_bgr)

    # Create window
    window_name = 'Color Grading - Saturation Adjustment'
    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)

    # Create trackbar for saturation (0-200, default 100)
    cv2.createTrackbar('Saturation', window_name, 100, 300, on_saturation_change)

    # Show initial image
    adjusted_hsv = adjust_saturation(display_hsv, 100)
    adjusted_bgr = cv2.cvtColor(adjusted_hsv, cv2.COLOR_HSV2BGR)
    cv2.imshow(window_name, adjusted_bgr)

    print("Saturation Adjustment Tool")
    print("===========================")
    print("Use the 'Saturation' slider to adjust the image saturation")
    print("0 = Grayscale, 100 = Original, 200 = Maximum Saturation")
    print("\nPress any key to close the window")

    # Wait for key press to close
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    color_grading("../../../testdata/dop10rgbi_32_342_5676_1_nw_2025.jp2")
