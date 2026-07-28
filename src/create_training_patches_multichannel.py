from pathlib import Path
import random

import cv2
import numpy as np
import rasterio
from rasterio.windows import Window
from rasterio.warp import reproject, Resampling


RGB_PATH = Path("data/multichannel_tcd/raw/dop/dop10rgbi_32_481_5770_1_nw_2024.jp2")
NDVI_PATH = Path("data/multichannel_tcd/derived/ndvi/ndvi_32_481_5770.tif")
NDOM_PATH = Path("data/multichannel_tcd/raw/ndom/ndom50_32481_5770_1_nw_2024.tif")
MASK_PATH = Path("data/multichannel_tcd/annotations/masks/mask_32_481_5770_binary.tif")

OUT_BASE = Path("data/multichannel_tcd/patches_5770")

PATCH_SIZE = 256
STRIDE = 128

MIN_TREE_RATIO = 0.002
NEGATIVE_KEEP_PROBABILITY = 0.08
VAL_RATIO = 0.2

random.seed(42)


def ensure_dirs(split):
    for sub in ["rgb", "ndvi", "ndom", "masks"]:
        (OUT_BASE / split / sub).mkdir(parents=True, exist_ok=True)


def normalize_to_uint8(arr, min_val, max_val):
    arr = arr.astype(np.float32)
    arr = np.clip(arr, min_val, max_val)
    arr = (arr - min_val) / (max_val - min_val + 1e-8)
    return (arr * 255).astype(np.uint8)


ensure_dirs("train")
ensure_dirs("val")

saved_train = 0
saved_val = 0
skipped = 0

with rasterio.open(RGB_PATH) as rgb_src, \
     rasterio.open(NDVI_PATH) as ndvi_src, \
     rasterio.open(NDOM_PATH) as ndom_src, \
     rasterio.open(MASK_PATH) as mask_src:

    width = rgb_src.width
    height = rgb_src.height

    for y in range(0, height - PATCH_SIZE + 1, STRIDE):
        for x in range(0, width - PATCH_SIZE + 1, STRIDE):

            window = Window(x, y, PATCH_SIZE, PATCH_SIZE)

            mask = mask_src.read(1, window=window)
            mask = (mask > 0).astype(np.uint8)

            tree_ratio = mask.mean()

            if tree_ratio < MIN_TREE_RATIO:
                if random.random() > NEGATIVE_KEEP_PROBABILITY:
                    skipped += 1
                    continue

            rgb = rgb_src.read([1, 2, 3], window=window)
            rgb = np.transpose(rgb, (1, 2, 0)).astype(np.uint8)

            ndvi = ndvi_src.read(1, window=window)
            ndvi_uint8 = normalize_to_uint8(ndvi, -1, 1)

            dst_transform = rgb_src.window_transform(window)
            ndom_resampled = np.zeros((PATCH_SIZE, PATCH_SIZE), dtype=np.float32)

            reproject(
                source=rasterio.band(ndom_src, 1),
                destination=ndom_resampled,
                src_transform=ndom_src.transform,
                src_crs=ndom_src.crs,
                dst_transform=dst_transform,
                dst_crs=rgb_src.crs,
                resampling=Resampling.bilinear,
            )

            ndom_resampled = np.nan_to_num(ndom_resampled, nan=0.0)
            ndom_resampled[ndom_resampled < 0] = 0
            ndom_uint8 = normalize_to_uint8(ndom_resampled, 0, 30)

            split = "val" if random.random() < VAL_RATIO else "train"

            stem = f"32481_5770_x{x}_y{y}"

            cv2.imwrite(
                str(OUT_BASE / split / "rgb" / f"{stem}.png"),
                cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
            )
            cv2.imwrite(
                str(OUT_BASE / split / "ndvi" / f"{stem}.png"),
                ndvi_uint8,
            )
            cv2.imwrite(
                str(OUT_BASE / split / "ndom" / f"{stem}.png"),
                ndom_uint8,
            )
            cv2.imwrite(
                str(OUT_BASE / split / "masks" / f"{stem}.png"),
                mask * 255,
            )

            if split == "train":
                saved_train += 1
            else:
                saved_val += 1

print("Patches created.")
print(f"Train patches: {saved_train}")
print(f"Val patches:   {saved_val}")
print(f"Skipped:       {skipped}")