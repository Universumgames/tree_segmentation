from collections.abc import Callable
from enum import Enum
from typing import cast

from tile_processor.models import TileAssets

import rasterio
import numpy as np
import cv2 as cv

from tile_processor.processing.image_ops import adjust_saturation

class MaskingType(Enum):
    RGB = "rgb"
    HSV = "hsv"


MaskFormula = Callable[..., np.ndarray]


def _resolve_mode(mode: MaskingType | str) -> MaskingType:
    if isinstance(mode, MaskingType):
        return mode

    try:
        return MaskingType(mode.lower())
    except ValueError as exc:
        raise ValueError(f"Mode must be either RGB or HSV. Got mode={mode}") from exc


def vegetation_masking(
    tile: TileAssets,
    mode: MaskingType | str = MaskingType.HSV,
    mask_formula: MaskFormula | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create a vegetation mask from a 4-channel DOP (RGBI) image.

    Reads the DOP file referenced by ``tile.dop_file``, extracts the RGB channels,
    normalizes them to 0-255 uint8 and returns a binary mask plus a masked RGB image
    where only pixels matching the vegetation rule are kept.

    Vegetation rule (keeps pixels that satisfy all):
      - green value > 10
      - red value < 50
      - blue value < 50

    Returns:
      (mask, masked_rgb)
      - mask: 2D uint8 array with values 0 or 255
      - masked_rgb: 3-channel uint8 image where non-matching pixels are set to 0

    Args:
      tile: Input tile containing the DOP file path.
      mode: Preset mask mode used when ``mask_formula`` is not provided.
      mask_formula: Optional callable that receives the prepared arrays as keyword
        arguments and must return a 2D boolean mask. Available keywords include:
        ``rgb``, ``hsv``, ``original_rgb``, ``R``, ``G``, ``B``, ``H``, ``S``, ``V``.
    """
    dop_path = tile.dop_file

    with rasterio.open(dop_path) as src:
        arr = src.read()  # shape: (bands, rows, cols)

    if arr.ndim != 3 or arr.shape[0] < 3:
        raise ValueError(f"DOP image must contain at least 3 bands (RGB). Got shape={arr.shape}")

    # Convert to H x W x C with channels in R,G,B order
    rgb = arr[:3].transpose(1, 2, 0).astype(np.uint8)

    # Convert BGR to HSV for saturation adjustment
    hsv = cv.cvtColor(rgb, cv.COLOR_RGB2HSV)

    # Normalize channels to 0-255 (preserve relative intensities)
    #rgb_adjusted = cv.normalize(rgb, None, 0, 255, cv.NORM_MINMAX).astype(np.uint8)

    hsv_adjusted = cast(np.ndarray, adjust_saturation(hsv, saturation_factor=240))
    bgr_adjusted = cast(np.ndarray, cv.cvtColor(hsv_adjusted, cv.COLOR_HSV2BGR))
    rgb_adjusted = cast(np.ndarray, cv.cvtColor(bgr_adjusted, cv.COLOR_BGR2RGB))

    # Channels are in R,G,B order
    R = rgb_adjusted[:, :, 0]
    G = rgb_adjusted[:, :, 1]
    B = rgb_adjusted[:, :, 2]

    H = hsv_adjusted[:, :, 0]
    S = hsv_adjusted[:, :, 1]
    V = hsv_adjusted[:, :, 2]

    rgb_mask_formula = lambda: (G > 100) & (R < 100) & (B < 100)
    hsv_mask_formula = lambda: (H > 35) & (H < 85) & (V > 40)

    if mask_formula is not None:
        mask_bool: np.ndarray = np.asarray(
            mask_formula(
                rgb=rgb_adjusted,
                hsv=hsv_adjusted,
                original_rgb=rgb,
                R=R,
                G=G,
                B=B,
                H=H,
                S=S,
                V=V,
            ),
            dtype=bool,
        )
    else:
        mode = _resolve_mode(mode)

        if mode == MaskingType.RGB:
            mask_bool = cast(np.ndarray, rgb_mask_formula())
        elif mode == MaskingType.HSV:
            mask_bool = cast(np.ndarray, hsv_mask_formula())
        else:
            raise ValueError(f"Mode must be either RGB or HSV. Got mode={mode}")

    if mask_bool.shape != rgb_adjusted.shape[:2]:
        raise ValueError(
            "mask_formula must return a 2D boolean mask with the same height and width as the input image"
        )

    mask = cast(np.ndarray, mask_bool.astype(np.uint8) * 255)

    # Preserve the adjusted colors exactly for pixels inside the mask and set
    # pixels outside the mask to black. Using a copy and boolean indexing on
    # the inverse mask is clearer and avoids accidental shape/indexing issues.

    masked_rgb: np.ndarray = np.zeros_like(rgb_adjusted)
    masked_rgb[mask_bool] = rgb_adjusted[mask_bool]

    return mask, masked_rgb, rgb_adjusted


if __name__ == "__main__":
    # Example usage
    from pathlib import Path

    tile = TileAssets(
        tile=None,  # type: ignore[arg-type]
        dop_file=Path("../../testdata/dop10rgbi_32_342_5676_1_nw_2025.jp2"),
        lidar_file=None,  # type: ignore[arg-type]
    )

    mask, masked_rgb, rgb_norm = vegetation_masking(
        tile,
        mask_formula=lambda **channels: (channels["G"] > 100) & (channels["R"] < 100) & (channels["B"] < 100),
    )

    cv.imshow("Vegetation Mask", mask)
    cv.imshow("Masked RGB", cv.cvtColor(masked_rgb, cv.COLOR_RGB2BGR))
    cv.imshow("Rgb Norm", cv.cvtColor(rgb_norm, cv.COLOR_RGB2BGR))
    cv.waitKey(0)


def laz_similarity_area_mask(
    heights: np.ndarray | None,
    similarity: float = 0.2,
    min_area: float = 10,
    max_area: float = 1e6,
    resolution: float = 0.1,
    area_in_meters: bool = False,
) -> np.ndarray:
    """
    Create a binary mask from a LAZ height image by grouping "similar" heights and
    keeping connected components whose areas are within [min_area, max_area].

    Args:
      heights: 2D float array of height values
      similarity: bin size for height grouping (same units as heights)
      min_area: minimum area to keep (in pixels unless ``area_in_meters`` is True)
      max_area: maximum area to keep (in pixels unless ``area_in_meters`` is True)
      resolution: grid resolution (meters per pixel); used to convert meter² to pixels
      area_in_meters: if True, min_area/max_area are interpreted as square meters

    Returns:
      mask_uint8_255: Binary mask with values 0 or 255
    """
    if heights is None:
        raise ValueError("heights (2D array) must be provided")

    if similarity <= 0:
        raise ValueError("similarity must be > 0")

    heights = np.asarray(heights)

    # Convert color image (3-4 channels) to grayscale
    if heights.ndim == 3 and heights.shape[2] in (3, 4):
        heights = cv.cvtColor(heights.astype(np.uint8), cv.COLOR_BGR2GRAY).astype(np.float64)

    # Convert area constraints from meters² to pixels if needed
    if area_in_meters:
        pix_per_m2 = (1.0 / resolution) ** 2
        min_area_px = max(1, int(np.ceil(min_area * pix_per_m2)))
        max_area_px = int(np.floor(max_area * pix_per_m2))
    else:
        min_area_px = max(1, int(np.ceil(min_area)))
        max_area_px = int(np.floor(max_area))

    # Find valid (finite) height values
    valid_mask = np.isfinite(heights)
    if not np.any(valid_mask):
        return np.zeros_like(heights, dtype=np.uint8)

    # Quantize heights into bins
    bins = np.full(heights.shape, np.iinfo(np.int32).min, dtype=np.int32)
    bins[valid_mask] = np.floor(heights[valid_mask] / similarity).astype(np.int32)

    # Initialize output arrays
    final_mask = np.zeros_like(bins, dtype=np.uint8)

    # Get unique bins with sufficient total area
    unique_bins, counts = np.unique(bins[valid_mask], return_counts=True)
    valid_bins = unique_bins[(counts >= min_area_px) & (counts <= max_area_px)]

    if valid_bins.size == 0:
        return np.zeros_like(heights, dtype=np.uint8)

    # Extract connected components from each bin
    for b in valid_bins:
        bin_mask = (bins == b).astype(np.uint8)
        _, labels, stats, _ = cv.connectedComponentsWithStats(bin_mask, connectivity=8)

        component_keep = (stats[:, cv.CC_STAT_AREA] >= min_area_px) & (stats[:, cv.CC_STAT_AREA] <= max_area_px)
        component_keep[0] = False  # never keep the background component

        if not np.any(component_keep):
            continue

        final_mask[component_keep[labels]] = 255

    return final_mask
