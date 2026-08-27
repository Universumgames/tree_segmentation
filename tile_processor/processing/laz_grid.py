from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from tile_processor.processing.laz_loader import load_and_normalize_laz


def load_lidar_height_grid(path: Path, target_width: int, target_height: int) -> np.ndarray:
    """Rasterize a LAZ file into a sparse height grid aligned to a target image size."""
    heights = load_and_normalize_laz(path)

    # Resize to target dimensions
    heights = cv2.resize(heights, (target_width, target_height), interpolation=cv2.INTER_NEAREST)

    return heights




