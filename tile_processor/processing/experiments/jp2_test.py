from pathlib import Path

import cv2 as cv
import rasterio
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
test_file = PROJECT_ROOT / "testdata/dop10rgbi_32_342_5676_1_nw_2025.jp2"

with rasterio.open(test_file) as src:
    rawData = src.read()

print(rawData.shape)

rgbImage = rawData[:3].transpose(1, 2, 0)
infraredImage = rawData[3]

rgbImage = cv.normalize(rgbImage, None, 0, 255, cv.NORM_MINMAX).astype('uint8')
cv.imshow("RGB", rgbImage)

ir = infraredImage
c_min, c_max = np.percentile(ir, (2, 98))
ir = np.clip(ir, c_min, c_max)
ir_norm = ((ir - c_min) / (c_max - c_min) * 255).astype(np.uint8)
#ir_color = cv.applyColorMap(ir_norm, cv.COLORMAP_JET)
cv.imshow("Infrared", ir_norm)

cv.waitKey(0)
pass
