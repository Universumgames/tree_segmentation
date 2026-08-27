"""Interactive HSV range explorer for vegetation masking.

Place this file into `tile_processor/tree_segmentation/experiments/` and run it to open
an interactive window with trackbars for H/S/V min/max and saturation
adjustment. Use the sliders to find the best thresholds for vegetation
segmentation and press 's' to print/save the current threshold values or
press 'q'/Esc to quit.

Example:
  python -m tile_processor.tree_segmentation.experiments.hsv_explorer --image ../../testdata/dop10rgbi_32_342_5676_1_nw_2025.jp2
"""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import rasterio
import numpy as np
import cv2 as cv
from tile_processor.processing.image_ops import adjust_saturation


def read_rgb(path: Path) -> np.ndarray:
    """Read an image (>=3 bands) via rasterio and return an HxWx3 RGB uint8 array."""
    with rasterio.open(path) as src:
        arr = src.read()

    if arr.ndim != 3 or arr.shape[0] < 3:
        raise ValueError(f"Input image must have at least 3 bands (RGB). Got shape={arr.shape}")

    rgb = arr[:3].transpose(1, 2, 0).astype(np.uint8)
    return rgb


def make_display(img: np.ndarray, max_dim: int = 1024) -> tuple[np.ndarray, float]:
    """Scale image down for display if larger than max_dim. Returns (resized_img, scale)."""
    h, w = img.shape[:2]
    scale = 1.0
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        new_w = int(w * scale)
        new_h = int(h * scale)
        img = cv.resize(img, (new_w, new_h), interpolation=cv.INTER_AREA)
    return img, scale


def apply_thresholds(hsv: np.ndarray, thr: dict, sat_factor: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Apply HSV thresholds.

    If `sat_factor` is provided the function will first call
    `adjust_saturation(hsv, sat_factor)`; otherwise it assumes `hsv` is
    already saturation-adjusted.

    thr: dict with keys 'hmin','hmax','smin','smax','vmin','vmax'
    sat_factor: percent, e.g., 100 = original, 200 = double saturation, or None
    Returns (mask_uint8_255, mask_bool)
    """
    if sat_factor is not None:
        hsv_adj = adjust_saturation(hsv, sat_factor)
    else:
        hsv_adj = hsv

    H = hsv_adj[:, :, 0]
    S = hsv_adj[:, :, 1]
    V = hsv_adj[:, :, 2]

    hmin, hmax = thr["hmin"], thr["hmax"]
    smin, smax = thr["smin"], thr["smax"]
    vmin, vmax = thr["vmin"], thr["vmax"]

    # handle hue wrap-around (e.g., hmin>hmax)
    if hmin <= hmax:
        hm = (H >= hmin) & (H <= hmax)
    else:
        hm = (H >= hmin) | (H <= hmax)

    sm = (S >= smin) & (S <= smax)
    vm = (V >= vmin) & (V <= vmax)

    mask_bool = hm & sm & vm
    mask = (mask_bool.astype(np.uint8) * 255)

    return mask, mask_bool


def nothing(x):
    return None


def run_explorer(image_path: Path) -> None:
    rgb = read_rgb(image_path)

    # convert to HSV for thresholding
    hsv = cv.cvtColor(rgb, cv.COLOR_RGB2HSV)

    display_rgb, scale = make_display(rgb)
    display_bgr = cv.cvtColor(display_rgb, cv.COLOR_RGB2BGR)
    display_hsv = cv.cvtColor(display_bgr, cv.COLOR_BGR2HSV)

    window_name = "HSV Explorer"
    cv.namedWindow(window_name, cv.WINDOW_NORMAL)

    # create trackbars
    cv.createTrackbar("H min", window_name, 28, 179, nothing)
    cv.createTrackbar("H max", window_name, 90, 179, nothing)
    cv.createTrackbar("S min", window_name, 40, 255, nothing)
    cv.createTrackbar("S max", window_name, 255, 255, nothing)
    cv.createTrackbar("V min", window_name, 89, 255, nothing)
    cv.createTrackbar("V max", window_name, 154, 255, nothing)
    cv.createTrackbar("Sat %", window_name, 300, 300, nothing)

    help_text = (
        "Keys: q/ESC=quit, s=save combined image. Trackbars control H(0-179) S/V(0-255) and saturation%"
    )

    save_dir = Path(__file__).parent / "hsv_explorer"

    while True:
        hmin = cv.getTrackbarPos("H min", window_name)
        hmax = cv.getTrackbarPos("H max", window_name)
        smin = cv.getTrackbarPos("S min", window_name)
        smax = cv.getTrackbarPos("S max", window_name)
        vmin = cv.getTrackbarPos("V min", window_name)
        vmax = cv.getTrackbarPos("V max", window_name)
        sat_pct = cv.getTrackbarPos("Sat %", window_name)

        thr = {"hmin": hmin, "hmax": hmax, "smin": smin, "smax": smax, "vmin": vmin, "vmax": vmax}

        # adjust saturation for display and masking using project function
        hsv_adj = adjust_saturation(display_hsv, sat_pct)

        # compute mask on the adjusted HSV (no further adjustment in apply_thresholds)
        mask_disp, mask_bool_disp = apply_thresholds(hsv_adj, thr, sat_factor=None)

        # convert adjusted HSV back to BGR for display
        adjusted_bgr = cv.cvtColor(hsv_adj, cv.COLOR_HSV2BGR)

        # masked image uses the adjusted colors
        masked_bgr = adjusted_bgr.copy()
        masked_bgr[~mask_bool_disp] = 0

        # compose side-by-side view: adjusted (unmasked) | mask | masked
        # mask as BGR
        mask_bgr = cv.cvtColor(mask_disp, cv.COLOR_GRAY2BGR)

        # ensure same heights (use the adjusted image as the preview on the left)
        h, w = adjusted_bgr.shape[:2]
        mask_bgr = cv.resize(mask_bgr, (w, h))
        masked_bgr = cv.resize(masked_bgr, (w, h))

        combined = np.hstack([adjusted_bgr, mask_bgr, masked_bgr])

        # draw help text
        cv.putText(combined, help_text, (10, 20), cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        cv.imshow(window_name, combined)

        key = cv.waitKey(50) & 0xFF
        if key == ord("q") or key == 27:
            break
        if key == ord("s"):
            save_dir.mkdir(parents=True, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = (
                f"{image_path.stem}_h{hmin}-{hmax}_s{smin}-{smax}_v{vmin}-{vmax}"
                f"_sat{sat_pct}_{timestamp}.png"
            )
            out_path = save_dir / filename
            cv.imwrite(str(out_path), combined)
            print(f"Saved combined image to {out_path}")
            print("Current thresholds:", thr, "Sat%:", sat_pct, "Scale:", scale)

    cv.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="HSV range interactive explorer")
    p.add_argument("--image", type=Path, required=False, help="Path to image (JP2/other).")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    default = Path(__file__).parents[3] / "testdata" / "dop10rgbi_32_342_5676_1_nw_2025.jp2"
    img = args.image or default
    if not img.exists():
        print(f"Image not found: {img}")
    else:
        run_explorer(img)

