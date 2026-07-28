from pathlib import Path

import rasterio
import numpy as np


DOP_DIR = Path("data/multichannel_tcd/raw/dop")
OUT_DIR = Path("data/multichannel_tcd/derived/ndvi")

OUT_DIR.mkdir(parents=True, exist_ok=True)


def extract_tile_id(path: Path) -> str:
    # dop10rgbi_32_280_5652_1_nw_2025.jp2
    parts = path.stem.split("_")
    return f"{parts[1]}{parts[2]}_{parts[3]}_{parts[4]}_{parts[5]}"


for dop_path in DOP_DIR.glob("*.jp2"):
    print(f"Processing {dop_path.name}")

    tile_id = extract_tile_id(dop_path)
    out_path = OUT_DIR / f"ndvi_{tile_id}.tif"

    with rasterio.open(dop_path) as src:
        red = src.read(1).astype(np.float32)
        nir = src.read(4).astype(np.float32)

        denominator = nir + red
        ndvi = np.where(
            denominator == 0,
            0,
            (nir - red) / denominator
        )

        ndvi = np.clip(ndvi, -1, 1).astype(np.float32)

        profile = src.profile.copy()
        profile.update(
            count=1,
            dtype="float32",
            driver="GTiff",
            compress="lzw"
        )

        with rasterio.open(out_path, "w", **profile) as dst:
            dst.write(ndvi, 1)

    print(f"Saved: {out_path.name}")

print("NDVI created.")