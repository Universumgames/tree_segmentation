from __future__ import annotations

from pathlib import Path

import cv2 as cv

from tile_processor.processing.image_ops import write_image


def create_patches(image_file: Path, output_dir: Path, patch_size: int) -> list[Path]:
    image = cv.imread(str(image_file), cv.IMREAD_UNCHANGED)
    if image is None:
        raise IOError(f"Could not read image from {image_file}.")

    output_dir.mkdir(parents=True, exist_ok=True)
    height, width = image.shape[:2]
    patch_files = []

    for y in range(0, height, patch_size):
        for x in range(0, width, patch_size):
            patch = image[y : y + patch_size, x : x + patch_size]
            patch_height, patch_width = patch.shape[:2]

            if patch_height != patch_size or patch_width != patch_size:
                patch = cv.copyMakeBorder(
                    patch,
                    top=0,
                    bottom=patch_size - patch_height,
                    left=0,
                    right=patch_size - patch_width,
                    borderType=cv.BORDER_CONSTANT,
                    value=0,
                )

            patch_file = output_dir / f"{image_file.stem}_x{x:04d}_y{y:04d}.png"
            write_image(patch_file, patch)
            patch_files.append(patch_file)

    return patch_files

