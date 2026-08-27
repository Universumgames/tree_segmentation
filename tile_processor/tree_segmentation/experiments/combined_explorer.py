"""Combined HSV + LIDAR chaotic mask explorer for vegetation segmentation.

This explorer combines color-based (HSV) vegetation detection with LIDAR-based
chaotic noise detection. It uses trackbars to adjust HSV thresholds and
saturation, and displays a multi-panel view with:
  1. HSV-adjusted color preview
  2. HSV color mask
  3. Color-mask result
  4. LIDAR chaotic mask
  5. Combined mask (AND of both)
  6. Final combined masked result

Place this file into `tile_processor/tree_segmentation/experiments/` and run it.

Example:
  python -m tile_processor.tree_segmentation.experiments.combined_explorer \
    --image ../../testdata/dop10rgbi_32_342_5676_1_nw_2025.jp2 \
    --laz ../../testdata/3dm_32_342_5676_1_nw.laz
"""
from __future__ import annotations

import argparse
from pathlib import Path

import rasterio
import numpy as np
import cv2 as cv
from tile_processor.processing.image_ops import adjust_saturation
from tile_processor.processing.laz_loader import load_and_normalize_laz


def read_rgb(path: Path) -> np.ndarray:
    """Read an image (>=3 bands) via rasterio and return an HxWx3 RGB uint8 array."""
    with rasterio.open(path) as src:
        arr = src.read()

    if arr.ndim != 3 or arr.shape[0] < 3:
        raise ValueError(f"Input image must have at least 3 bands (RGB). Got shape={arr.shape}")

    rgb = arr[:3].transpose(1, 2, 0).astype(np.uint8)
    return rgb


def make_display(img: np.ndarray, max_dim: int = 512) -> tuple[np.ndarray, float]:
    """Scale image down for display if larger than max_dim. Returns (resized_img, scale)."""
    h, w = img.shape[:2]
    scale = 1.0
    if max(h, w) > max_dim:
        scale = max_dim / float(max(h, w))
        new_w = int(w * scale)
        new_h = int(h * scale)
        img = cv.resize(img, (new_w, new_h), interpolation=cv.INTER_AREA)
    return img, scale


def apply_hsv_thresholds(hsv: np.ndarray, thr: dict, sat_factor: int | None = None) -> tuple[np.ndarray, np.ndarray]:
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
    mask = np.asarray(mask_bool, dtype=np.uint8) * np.uint8(255)

    return np.asarray(mask, dtype=np.uint8), np.asarray(mask_bool, dtype=bool)


def compute_chaotic_mask(laz_data: np.ndarray) -> np.ndarray:
    """Compute a chaotic-score map (0..255) from LIDAR data."""

    img_f = laz_data.astype(np.float32)

    # ============================================================
    # 1. MULTI-SCALE LOCAL VARIANCE (energy / intensity variation)
    # ============================================================
    def local_variance(image, ksize):
        mean = cv.blur(image, (ksize, ksize))
        mean_sq = cv.blur(image ** 2, (ksize, ksize))
        return mean_sq - mean ** 2

    var_small = local_variance(img_f, 5)
    var_large = local_variance(img_f, 21)

    multi_scale_var = var_large - var_small
    multi_scale_var = cv.normalize(multi_scale_var, None, 0, 255, cv.NORM_MINMAX).astype(np.uint8)

    # ============================================================
    # FAST BLOCK ENTROPY MAP
    # ============================================================
    block_size = 16
    quant_levels = 16

    quant = (img_f // (256 // quant_levels)).astype(np.uint8)

    h, w = quant.shape
    entropy_map = np.zeros((h // block_size, w // block_size), dtype=np.float32)

    for by in range(0, h - block_size, block_size):
        for bx in range(0, w - block_size, block_size):
            block = quant[by:by + block_size, bx:bx + block_size]

            hist = np.bincount(block.ravel(), minlength=quant_levels).astype(np.float32)
            prob = hist / hist.sum()
            prob = prob[prob > 0]

            entropy_map[by // block_size, bx // block_size] = -np.sum(prob * np.log2(prob))

    entropy_norm = cv.resize(
        cv.normalize(entropy_map, None, 0, 255, cv.NORM_MINMAX).astype(np.uint8),
        (w, h),
        interpolation=cv.INTER_NEAREST
    )

    entropy_norm = cv.normalize(entropy_norm, None, 0, 255, cv.NORM_MINMAX).astype(np.uint8)

    # normalize components
    var_n = cv.normalize(multi_scale_var, None, 0, 1, cv.NORM_MINMAX)
    ent_n = cv.normalize(entropy_norm, None, 0, 1, cv.NORM_MINMAX)

    # chaotic = high entropy + high variance
    chaotic_map = (0.6 * ent_n + 0.4 * var_n)
    chaotic_map = cv.normalize(chaotic_map, None, 0, 255, cv.NORM_MINMAX).astype(np.uint8)
    return chaotic_map

def nothing(x):
    return None


def run_explorer(image_path: Path, laz_path: Path, output_dir: Path, image_size: int = 512) -> None:
    rgb = read_rgb(image_path)
    laz_data = load_and_normalize_laz(laz_path)

    # Scale for display
    display_rgb, rgb_scale = make_display(rgb, max_dim=image_size)
    display_bgr = cv.cvtColor(display_rgb, cv.COLOR_RGB2BGR)
    display_hsv = cv.cvtColor(display_bgr, cv.COLOR_BGR2HSV)

    # Compute chaotic score map once at display resolution; threshold is interactive.
    chaotic_map = compute_chaotic_mask(laz_data)
    chaotic_map = cv.resize(chaotic_map, (display_rgb.shape[1], display_rgb.shape[0]), interpolation=cv.INTER_AREA)

    window_name = "Combined HSV + LIDAR Chaotic Explorer"
    cv.namedWindow(window_name, cv.WINDOW_NORMAL)

    # create trackbars
    cv.createTrackbar("H min", window_name, 35, 179, nothing)
    cv.createTrackbar("H max", window_name, 75, 179, nothing)
    cv.createTrackbar("S min", window_name, 40, 255, nothing)
    cv.createTrackbar("S max", window_name, 255, 255, nothing)
    cv.createTrackbar("V min", window_name, 40, 255, nothing)
    cv.createTrackbar("V max", window_name, 255, 255, nothing)
    cv.createTrackbar("Sat %", window_name, 300, 300, nothing)
    cv.createTrackbar("Chaos Thr", window_name, 1, 255, nothing)

    help_text = (
        "Keys: q/ESC=quit, s=print thresholds. Trackbars: HSV(0-179/0-255) Sat% Chaos"
    )

    iteration = 0

    while True:
        hmin = cv.getTrackbarPos("H min", window_name)
        hmax = cv.getTrackbarPos("H max", window_name)
        smin = cv.getTrackbarPos("S min", window_name)
        smax = cv.getTrackbarPos("S max", window_name)
        vmin = cv.getTrackbarPos("V min", window_name)
        vmax = cv.getTrackbarPos("V max", window_name)
        sat_pct = cv.getTrackbarPos("Sat %", window_name)
        chaos_thr = cv.getTrackbarPos("Chaos Thr", window_name)

        thr = {"hmin": hmin, "hmax": hmax, "smin": smin, "smax": smax, "vmin": vmin, "vmax": vmax}

        # ============================================================
        # HSV MASKING
        # ============================================================
        hsv_adj = adjust_saturation(display_hsv, sat_pct)
        hsv_mask, hsv_mask_bool = apply_hsv_thresholds(hsv_adj, thr, sat_factor=None)

        # ============================================================
        # CHAOTIC MASKING
        # ============================================================
        chaotic_mask_bool = chaotic_map >= chaos_thr
        chaotic_mask = (chaotic_mask_bool.astype(np.uint8) * 255)

        # ============================================================
        # COMBINED MASKING (AND operation)
        # ============================================================
        combined_mask_bool = hsv_mask_bool & chaotic_mask_bool
        combined_mask = (combined_mask_bool.astype(np.uint8) * 255)

        # ============================================================
        # VISUALIZATION
        # ============================================================
        # Convert adjusted HSV back to BGR for display
        adjusted_bgr = cv.cvtColor(hsv_adj, cv.COLOR_HSV2BGR)

        # Color-mask result (HSV mask only)
        color_mask_result = adjusted_bgr.copy()
        color_mask_result[~hsv_mask_bool] = 0

        # Final masked result (color image with only combined mask areas)
        final_result = adjusted_bgr.copy()
        final_result[~combined_mask_bool] = 0

        # Convert single-channel masks to BGR for proper display
        hsv_mask_bgr = cv.cvtColor(hsv_mask, cv.COLOR_GRAY2BGR)
        chaotic_mask_bgr = cv.cvtColor(chaotic_mask, cv.COLOR_GRAY2BGR)
        combined_mask_bgr = cv.cvtColor(combined_mask, cv.COLOR_GRAY2BGR)

        # Ensure all panels have the same size, dtype and number of channels
        target_h, target_w = adjusted_bgr.shape[:2]

        def prepare_panel(img: np.ndarray, th: int, tw: int) -> np.ndarray:
            """Convert single-channel -> BGR, ensure uint8, and resize to (th, tw).

            This avoids subtle mismatches that cause panels to be invisible or
            incorrectly arranged when stacking with numpy.
            """
            if img is None:
                # create a black panel if img is missing
                panel = np.zeros((th, tw, 3), dtype=np.uint8)
                return panel

            # single-channel -> BGR
            if img.ndim == 2:
                panel = cv.cvtColor(img, cv.COLOR_GRAY2BGR)
            else:
                panel = img.copy()

            # ensure uint8
            if panel.dtype != np.uint8:
                panel = panel.astype(np.uint8)

            # resize to target (width, height) expected by cv.resize: (tw, th)
            if panel.shape[0] != th or panel.shape[1] != tw:
                panel = cv.resize(panel, (tw, th), interpolation=cv.INTER_AREA)

            # ensure 3 channels
            if panel.ndim == 2:
                panel = cv.cvtColor(panel, cv.COLOR_GRAY2BGR)

            return panel

        # Prepare row1 panels
        p1 = prepare_panel(adjusted_bgr, target_h, target_w)
        p2 = prepare_panel(hsv_mask_bgr, target_h, target_w)
        p3 = prepare_panel(color_mask_result, target_h, target_w)
        row1 = np.hstack([p1, p2, p3])

        # Prepare row2 panels
        p4 = prepare_panel(chaotic_map, target_h, target_w)
        p5 = prepare_panel(chaotic_mask_bgr, target_h, target_w)
        p6 = prepare_panel(final_result, target_h, target_w)
        row2 = np.hstack([p4, p5, p6])

        # Combine rows (both rows have same width)
        combined_display = np.vstack([row1, row2])

        # draw help text
        cv.putText(combined_display, help_text, (10, 20), cv.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)

        cv.imshow(window_name, combined_display)

        key = cv.waitKey(50) & 0xFF
        if key == ord("q") or key == 27:
            break
        if key == ord("s"):
            print("=" * 60)
            print("Current HSV thresholds:", thr)
            print("Saturation %:", sat_pct)
            print("Chaos threshold:", chaos_thr)
            print("RGB scale:", rgb_scale)
            print("=" * 60)

        def save_imgs():
            cv.imwrite(output_dir / f"{image_size}_original_rgb.png", rgb)
            cv.imwrite(output_dir / f"{image_size}_original_laz.png", laz_data)
            cv.imwrite(output_dir / f"{image_size}_adjusted_bgr.png", adjusted_bgr)
            cv.imwrite(output_dir / f"{image_size}_hsv_mask.png", hsv_mask)
            cv.imwrite(output_dir / f"{image_size}_color_mask_result.png", color_mask_result)
            cv.imwrite(output_dir / f"{image_size}_chaotic_map.png", chaotic_map)
            cv.imwrite(output_dir / f"{image_size}_chaotic_mask.png", chaotic_mask)
            cv.imwrite(output_dir / f"{image_size}_combined_mask.png", combined_mask)
            cv.imwrite(output_dir / f"{image_size}_final_result.png", final_result)
            print(f"Saved current panels to {output_dir}")

        if key == ord("f"):
            save_imgs()

        if iteration == 0:
            save_imgs()
        iteration += 1


    cv.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Combined HSV + LIDAR chaotic interactive explorer")
    p.add_argument("--image", type=Path, required=False, help="Path to RGB image (JP2/other).")
    p.add_argument("--laz", type=Path, required=False, help="Path to LAZ file.")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    testdata_dir = Path(__file__).parents[3] / "testdata"
    img_path = args.image or testdata_dir / "dop10rgbi_32_342_5676_1_nw_2025.jp2"
    laz_path = args.laz or testdata_dir / "3dm_32_342_5676_1_nw.laz"

    out_dir = Path("combined_explorer")
    out_dir.mkdir(parents=True, exist_ok=True)

    if not img_path.exists():
        print(f"Image not found: {img_path}")
    elif not laz_path.exists():
        print(f"LAZ file not found: {laz_path}")
    else:
        run_explorer(img_path, laz_path, out_dir, 512)

