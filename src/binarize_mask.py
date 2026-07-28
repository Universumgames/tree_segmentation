from pathlib import Path

import numpy as np
import rasterio


IN_MASK = Path("data/multichannel_tcd/annotations/masks/mask_32_481_5770_clean.tif")
OUT_MASK = Path("data/multichannel_tcd/annotations/masks/mask_32_481_5770_binary.tif")

with rasterio.open(IN_MASK) as src:
    arr = src.read(1)
    meta = src.meta.copy()

binary = (arr > 0).astype("uint8")

meta.update({
    "dtype": "uint8",
    "count": 1,
    "nodata": 0,
    "compress": "lzw",
    "driver": "GTiff",
})

with rasterio.open(OUT_MASK, "w", **meta) as dst:
    dst.write(binary, 1)

print("Saved:", OUT_MASK)
print("shape:", binary.shape)
print("unique:", np.unique(binary))
print("tree pixels:", int(binary.sum()))
print("tree ratio:", float(binary.mean()))