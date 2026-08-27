

import argparse
import os
from pathlib import Path

import cv2
import numpy as np
from scipy.stats import entropy

from tile_processor.processing.laz_loader import load_and_normalize_laz


def run_explorer(laz_path: Path) -> None:
    laz = load_and_normalize_laz(laz_path)

    img_f = laz.astype(np.float32)

    # ============================================================
    # 1. MULTI-SCALE LOCAL VARIANCE (energy / intensity variation)
    # ============================================================
    def local_variance(image, ksize):
        mean = cv2.blur(image, (ksize, ksize))
        mean_sq = cv2.blur(image ** 2, (ksize, ksize))
        return mean_sq - mean ** 2

    var_small = local_variance(img_f, 5)
    var_large = local_variance(img_f, 21)

    multi_scale_var = var_large - var_small
    multi_scale_var = cv2.normalize(multi_scale_var, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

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

    entropy_norm = cv2.resize(
        cv2.normalize(entropy_map, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8),
        (w, h),
        interpolation=cv2.INTER_NEAREST
    )

    entropy_norm = cv2.normalize(entropy_norm, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    # ============================================================
    # 3. GLOBAL FREQUENCY ANALYSIS (FFT flatness)
    # ============================================================
    f = np.fft.fft2(img_f)
    fshift = np.fft.fftshift(f)
    mag = np.log1p(np.abs(fshift))

    # radial flattening measure (simple version)
    center = np.array(mag.shape) // 2
    cy, cx = center

    y, x = np.indices(mag.shape)
    r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)

    # bin radial energy
    r_bins = np.linspace(0, r.max(), 50)
    radial_energy = []

    for i in range(len(r_bins) - 1):
        mask = (r >= r_bins[i]) & (r < r_bins[i + 1])
        radial_energy.append(mag[mask].mean() if np.any(mask) else 0)

    radial_energy = np.array(radial_energy)

    # spectral flatness (higher = more chaotic)
    spectral_flatness = np.exp(np.mean(np.log(radial_energy + 1e-8))) / (np.mean(radial_energy) + 1e-8)

    # ============================================================
    # 4. CLASSIFICATION MAP (heuristic)
    # ============================================================
    # normalize components
    var_n = cv2.normalize(multi_scale_var, None, 0, 1, cv2.NORM_MINMAX)
    ent_n = cv2.normalize(entropy_norm, None, 0, 1, cv2.NORM_MINMAX)

    # chaotic = high entropy + high variance
    chaotic_map = (0.6 * ent_n + 0.4 * var_n)
    chaotic_map = cv2.normalize(chaotic_map, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    # structured = low entropy but high variance
    structured_map = ((1 - ent_n) * var_n)
    structured_map = cv2.normalize(structured_map, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    # ============================================================
    # DISPLAY
    # ============================================================
    cv2.imshow("Original", laz)
    cv2.imshow("Multi-scale Variance", multi_scale_var)
    cv2.imshow("Entropy Map (chaos)", entropy_norm)
    cv2.imshow("Chaotic Noise Map", chaotic_map)
    cv2.imshow("Structured Noise Map", structured_map)

    ### Save output
    os.mkdir("laz_explorer3") if not os.path.exists("laz_explorer3") else None
    cv2.imwrite("laz_explorer3/original.png", laz)
    cv2.imwrite("laz_explorer3/multi-scale.png", multi_scale_var)
    cv2.imwrite("laz_explorer3/entropy.png", entropy_norm)
    cv2.imwrite("laz_explorer3/chaotic.png", chaotic_map)
    cv2.imwrite("laz_explorer3/structured.png", structured_map)

    print("Spectral flatness (global chaos score):", spectral_flatness)

    cv2.waitKey(0)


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

