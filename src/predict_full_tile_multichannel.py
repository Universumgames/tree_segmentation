from pathlib import Path

import cv2
import numpy as np
import rasterio
import torch
import torch.nn.functional as F
import segmentation_models_pytorch as smp
from rasterio.windows import Window
from rasterio.warp import reproject, Resampling

# Config-box
# ---
RGB_PATH = Path("data/multichannel_tcd/raw/dop/dop10rgbi_32_342_5724_1_nw_2024.jp2")
NDVI_PATH = Path("data/multichannel_tcd/derived/ndvi/ndvi_32_342_5724.tif")
NDOM_PATH = Path("data/multichannel_tcd/raw/ndom/ndom50_32342_5724_1_nw_2024.tif")

MODEL_PATH = Path("models/m5_unet_best.pth")

OUT_DIR = Path("outputs/full_tile_32_342_5724_m5")
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_PRED = OUT_DIR / "prediction_32_342_5724.png"
OUT_OVERLAY = OUT_DIR / "overlay_32_342_5724.png"

PATCH_SIZE = 256
STRIDE = 128
THRESHOLD = 0.5


def normalize_to_uint8(arr, min_val, max_val):
    arr = arr.astype(np.float32)
    arr = np.clip(arr, min_val, max_val)
    arr = (arr - min_val) / (max_val - min_val + 1e-8)
    return (arr * 255).astype(np.uint8)


device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

model = smp.Unet(
    encoder_name="efficientnet-b3",
    encoder_weights=None,
    in_channels=5,
    classes=1,
    activation=None,
)
# ---

model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model = model.to(device)
model.eval()


with rasterio.open(RGB_PATH) as rgb_src, \
     rasterio.open(NDVI_PATH) as ndvi_src, \
     rasterio.open(NDOM_PATH) as ndom_src:

    width = rgb_src.width
    height = rgb_src.height

    pred_sum = np.zeros((height, width), dtype=np.float32)
    weight = np.zeros((height, width), dtype=np.float32)

    rgb_preview = np.zeros((height, width, 3), dtype=np.uint8)

    xs = list(range(0, width - PATCH_SIZE + 1, STRIDE))
    ys = list(range(0, height - PATCH_SIZE + 1, STRIDE))

    if xs[-1] != width - PATCH_SIZE:
        xs.append(width - PATCH_SIZE)
    if ys[-1] != height - PATCH_SIZE:
        ys.append(height - PATCH_SIZE)

    total = len(xs) * len(ys)
    counter = 0

    for y in ys:
        for x in xs:
            counter += 1

            if counter % 100 == 0:
                print(f"Processing patch {counter}/{total}")

            window = Window(x, y, PATCH_SIZE, PATCH_SIZE)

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

            rgb_norm = rgb.astype(np.float32) / 255.0
            ndvi_norm = ndvi_uint8.astype(np.float32) / 255.0
            ndom_norm = ndom_uint8.astype(np.float32) / 255.0

            image = np.dstack([rgb_norm, ndvi_norm, ndom_norm])
            tensor = np.transpose(image, (2, 0, 1))
            tensor = torch.tensor(tensor, dtype=torch.float32).unsqueeze(0).to(device)

            with torch.no_grad():
                pred = model(tensor)

                if pred.shape[-2:] != tensor.shape[-2:]:
                    pred = F.interpolate(
                        pred,
                        size=tensor.shape[-2:],
                        mode="bilinear",
                        align_corners=False,
                    )

                pred = torch.sigmoid(pred)
                pred = pred.squeeze().cpu().numpy()

            pred_sum[y:y+PATCH_SIZE, x:x+PATCH_SIZE] += pred
            weight[y:y+PATCH_SIZE, x:x+PATCH_SIZE] += 1

            rgb_preview[y:y+PATCH_SIZE, x:x+PATCH_SIZE] = rgb


weight[weight == 0] = 1
pred_avg = pred_sum / weight
pred_binary = (pred_avg > THRESHOLD).astype(np.uint8) * 255

cv2.imwrite(str(OUT_PRED), pred_binary)

overlay = rgb_preview.copy()
green = np.zeros_like(overlay)
green[:, :, 1] = 255

blended = cv2.addWeighted(overlay, 0.55, green, 0.45, 0)
mask = pred_binary > 0
overlay[mask] = blended[mask]

cv2.imwrite(str(OUT_OVERLAY), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

print(f"Saved prediction: {OUT_PRED}")
print(f"Saved overlay:    {OUT_OVERLAY}")
print("Full tile prediction finished.")