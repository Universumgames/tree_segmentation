from pathlib import Path

import laspy
import numpy as np
import matplotlib.pyplot as plt
import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[3]
test_file = PROJECT_ROOT / "testdata/3dm_32_342_5676_1_nw.laz"

las = laspy.read(test_file)

x, y, z = las.x, las.y, las.z

res = 0.1  # IMPORTANT

x_min, y_min = x.min(), y.min()
xi = ((x - x_min) / res).astype(np.int32)
yi = ((y - y_min) / res).astype(np.int32)

width = xi.max() + 1
height = yi.max() + 1

# Average per pixel
sum_img = np.zeros((height, width), dtype=np.float32)
count_img = np.zeros((height, width), dtype=np.int32)

for i in range(len(z)):
    sum_img[yi[i], xi[i]] += z[i]
    count_img[yi[i], xi[i]] += 1

img = sum_img / np.maximum(count_img, 1)
img[count_img == 0] = np.nan

# Fill gaps
img[np.isnan(img)] = np.nanmean(img)

# Smooth
img = cv2.GaussianBlur(img, (7, 7), 0)

# Robust normalization
p_low, p_high = np.percentile(img, [2, 98])
img = np.clip(img, p_low, p_high)

norm = ((img - p_low) / (p_high - p_low) * 255).astype(np.uint8)

## smooth image
norm = cv2.GaussianBlur(norm, (7, 7), 0)
norm = cv2.flip(norm, 0)

# Color map
color = cv2.applyColorMap(norm, cv2.COLORMAP_VIRIDIS)

cv2.imshow("LiDAR", color)

##### transform to ftt and filter out high frequencies
img = norm.astype(np.float32)

# Forward FFT
f = np.fft.fft2(img)
fshift = np.fft.fftshift(f)

# FFT magnitude BEFORE filtering
magnitude_before = np.log(np.abs(fshift) + 1)
magnitude_before = cv2.normalize(
    magnitude_before, None, 0, 255, cv2.NORM_MINMAX
).astype(np.uint8)

# Create low-pass mask
rows, cols = img.shape
crow, ccol = rows // 2, cols // 2

mask = np.zeros((rows, cols), np.uint8)

# Optional: keep low frequencies near center untouched
cv2.circle(mask, (ccol, crow), 1500, 1, -1)

def filterOutAngle(angle_deg, band_width):
    global mask

    # Length from center
    length = min(rows, cols) // 2

    angle = np.deg2rad(angle_deg)

    # Frequency artifacts are mirrored around center
    for sign in [-1, 1]:
        x2 = int(ccol + sign * length * np.sin(angle))
        y2 = int(crow + sign * length * np.cos(angle))

        cv2.line(
            mask,
            (ccol, crow),
            (x2, y2),
            0,
            thickness=band_width
        )

#filterOutAngle(130, 2)
filterOutAngle(0, 2)
filterOutAngle(90 , 2 )

# Apply mask
filtered_shift = fshift * mask

# Visualization AFTER
magnitude_after = np.log(np.abs(filtered_shift) + 1)
magnitude_after = cv2.normalize(
    magnitude_after, None, 0, 255, cv2.NORM_MINMAX
).astype(np.uint8)

# Inverse FFT
ishift = np.fft.ifftshift(filtered_shift)
img_back = np.fft.ifft2(ishift)
img_back = np.abs(img_back)

img_back = cv2.normalize(
    img_back, None, 0, 255, cv2.NORM_MINMAX
).astype(np.uint8)

# Display
cv2.imshow("Original", norm)
cv2.imshow("FFT Before", magnitude_before)
cv2.imshow("FFT After", magnitude_after)
cv2.imshow("Mask", (mask * 255).astype(np.uint8))
cv2.imshow("Filtered", img_back)


cv2.waitKey(0)
