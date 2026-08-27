from __future__ import annotations

from pathlib import Path

import cv2 as cv
import laspy
import numpy as np
import rasterio
from rasterio.enums import Resampling

from tile_processor.config import ProcessingConfig
from tile_processor.models import RenderMode, TileAssets
from tile_processor.processing.image_ops import stretch_to_uint8, write_image


def render_tile(
    assets: TileAssets,
    mode: RenderMode,
    output_dir: Path,
    config: ProcessingConfig,
    sequence_number: int,
) -> Path:
    output_file = output_dir / mode.value / output_filename(assets, mode, sequence_number)
    if output_file.exists() and not config.overwrite:
        return output_file

    if mode is RenderMode.RGB:
        image = read_dop_bands(assets.dop_file, [1, 2, 3], config.preview_size)
        write_image(output_file, cv.cvtColor(image, cv.COLOR_RGB2BGR))
    elif mode is RenderMode.INFRARED:
        image = read_dop_bands(assets.dop_file, [4], config.preview_size)
        write_image(output_file, image)
    elif mode is RenderMode.RGBI:
        image = read_dop_bands(assets.dop_file, [4, 1, 2], config.preview_size)
        write_image(output_file, cv.cvtColor(image, cv.COLOR_RGB2BGR))
    elif mode is RenderMode.RGB_LIDAR:
        if assets.lidar_file is None:
            raise ValueError(f"LiDAR file is required for mode {RenderMode.RGB_LIDAR.value}.")
        image = render_rgb_lidar(assets.dop_file, assets.lidar_file, config.preview_size)
        write_image(output_file, cv.cvtColor(image, cv.COLOR_RGB2BGR))
    else:
        raise ValueError(f"Unsupported render mode: {mode}")

    return output_file


def output_filename(assets: TileAssets, mode: RenderMode, sequence_number: int) -> str:
    return f"{sequence_number:04d}_{assets.tile.dop_name}_{mode.value}.png"


def read_dop_bands(jp2_file: Path, band_indexes: list[int], preview_size: int) -> np.ndarray:
    with rasterio.open(jp2_file) as source:
        if max(band_indexes) > source.count:
            raise ValueError(
                f"{jp2_file} has {source.count} bands, expected at least {max(band_indexes)}."
            )

        scale = max(source.width, source.height) / preview_size
        width = max(1, int(source.width / scale))
        height = max(1, int(source.height / scale))

        bands = source.read(
            indexes=band_indexes,
            out_shape=(len(band_indexes), height, width),
            resampling=Resampling.bilinear,
        )

    image = np.transpose(bands, (1, 2, 0))
    return stretch_to_uint8(image)


def render_rgb_lidar(jp2_file: Path, laz_file: Path, preview_size: int) -> np.ndarray:
    rgb = read_dop_bands(jp2_file, [1, 2, 3], preview_size)
    lidar_rgb = render_lidar(laz_file, rgb.shape[1], rgb.shape[0])
    return cv.addWeighted(rgb, 0.65, lidar_rgb, 0.35, 0)


def render_lidar(laz_file: Path, width: int, height: int) -> np.ndarray:
    las = laspy.read(laz_file)
    x = np.asarray(las.x)
    y = np.asarray(las.y)
    z = np.asarray(las.z)

    x_min, x_max = x.min(), x.max()
    y_min, y_max = y.min(), y.max()
    xi = np.clip(((x - x_min) / (x_max - x_min) * (width - 1)).astype(np.int32), 0, width - 1)
    yi = np.clip(((y_max - y) / (y_max - y_min) * (height - 1)).astype(np.int32), 0, height - 1)

    sum_img = np.zeros((height, width), dtype=np.float32)
    count_img = np.zeros((height, width), dtype=np.int32)
    np.add.at(sum_img, (yi, xi), z)
    np.add.at(count_img, (yi, xi), 1)

    lidar = np.divide(
        sum_img,
        count_img,
        out=np.full((height, width), np.nan, dtype=np.float32),
        where=count_img > 0,
    )
    lidar[np.isnan(lidar)] = np.nanmean(lidar)
    lidar = cv.GaussianBlur(lidar, (7, 7), 0)

    lidar_norm = stretch_to_uint8(lidar)
    lidar_bgr = cv.applyColorMap(lidar_norm, cv.COLORMAP_VIRIDIS)
    return cv.cvtColor(lidar_bgr, cv.COLOR_BGR2RGB)

