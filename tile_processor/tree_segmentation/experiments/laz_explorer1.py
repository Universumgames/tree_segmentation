"""Interactive LIDAR height grid explorer for LAZ-based segmentation.

Place this file into `tile_processor/tree_segmentation/experiments/` and run it to open
an interactive window with trackbars for similarity, min_area, and max_area.
Use the sliders to find the best parameters for LIDAR-based tree segmentation
and press 's' to print/save the current threshold values or press 'q'/Esc to quit.

Example:
  python -m tile_processor.tree_segmentation.experiments.laz_explorer --laz ../../testdata/3dm_32_342_5676_1_nw.laz
"""
from __future__ import annotations

import argparse
from pathlib import Path


import numpy as np
import cv2 as cv

from tile_processor.processing.laz_loader import load_and_normalize_laz
from tile_processor.tree_segmentation.masking import laz_similarity_area_mask



def nothing(x):
    return None


def run_explorer(laz_path: Path) -> None:
    """Run the interactive LIDAR explorer for the given LAZ file."""
    if not laz_path.exists():
        raise FileNotFoundError(f"LAZ file not found: {laz_path}")

    # Load LIDAR data (normalized uint8 heights) and prepare display image
    laz = load_and_normalize_laz(laz_path)
    heights = laz  # single-channel height image (uint8)
    display_laz = cv.applyColorMap(heights, cv.COLORMAP_VIRIDIS)
    # resolution used when building the height grid (meters per pixel).
    # load_and_normalize_laz uses 0.1 by default; expose here for printing.
    resolution = 0.1

    window_name = "LIDAR Explorer"
    cv.namedWindow(window_name, cv.WINDOW_NORMAL)

    area_limit = max(1, int(heights.shape[0] * heights.shape[1]))

    # Create trackbars
    cv.createTrackbar("Similarity x100", window_name, 20, 500, nothing)  # 0.20 = 20/100
    cv.createTrackbar("Min area (px)", window_name, 1, area_limit, nothing)
    cv.createTrackbar("Max area (px)", window_name, int(area_limit / 3), area_limit, nothing)

    help_text = (
        "Keys: q/ESC=quit, s=print parameters. Adjust Similarity (height bin size in m),\n"
        "Min/Max area (in pixels) to control LIDAR-based segmentation."
    )

    cached_state: tuple[float, int, int] | None = None
    cached_mask: np.ndarray | None = None
    cached_combined_view: np.ndarray | None = None

    while True:
        similarity = max(1, cv.getTrackbarPos("Similarity x100", window_name)) / 100.0
        min_area_px = max(1, cv.getTrackbarPos("Min area (px)", window_name))
        max_area_px = cv.getTrackbarPos("Max area (px)", window_name)

        area_min, area_max = sorted((min_area_px, max_area_px))
        current_state = (similarity, area_min, area_max)

        if current_state != cached_state:
            cached_mask = laz_similarity_area_mask(
                heights,
                similarity=similarity,
                min_area=area_min,
                max_area=area_max,
            )
            cached_state = current_state
            cached_combined_view = None

        if cached_combined_view is None:
            assert cached_mask is not None

            # Convert mask to BGR for display
            mask_bgr = cv.cvtColor(cached_mask, cv.COLOR_GRAY2BGR)

            # Create visualization: original heights | mask side by side
            combined_view = np.hstack([display_laz, mask_bgr])
            cv.putText(combined_view, help_text, (10, 20), cv.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
            cached_combined_view = combined_view

        combined_view = cached_combined_view
        assert combined_view is not None
        cv.imshow(window_name, combined_view)

        key = cv.waitKey(50) & 0xFF
        if key == ord("q") or key == 27:
            break
        if key == ord("s"):
            print(
                "Current LIDAR parameters:",
                {
                    "similarity": similarity,
                    "min_area_px": area_min,
                    "max_area_px": area_max,
                },
                "resolution_m_per_px:",
                resolution,
            )

    cv.destroyAllWindows()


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

