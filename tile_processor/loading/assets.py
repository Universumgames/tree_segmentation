from __future__ import annotations

from pathlib import Path

from tile_processor.config import DOP_BASE_URL, LIDAR_BASE_URL, PipelinePaths
from tile_processor.loading.download import download_file
from tile_processor.models import RenderMode, Tile, TileAssets


def ensure_tile_assets(tile: Tile, paths: PipelinePaths, modes: tuple[RenderMode, ...]) -> TileAssets:
    dop_file = ensure_dop(tile, paths)
    lidar_file = ensure_lidar(tile, paths) if RenderMode.RGB_LIDAR in modes or RenderMode.DL_ONLY in modes else None
    return TileAssets(tile=tile, dop_file=dop_file, lidar_file=lidar_file)


def ensure_dop(tile: Tile, paths: PipelinePaths) -> Path:
    testdata_file = paths.testdata_dir / tile.dop_filename
    if testdata_file.exists():
        return testdata_file

    local_file = paths.dop_download_dir / tile.dop_filename
    if not local_file.exists():
        print(f"Downloading DOP {tile.dop_filename} to {local_file} ...")
        download_file(DOP_BASE_URL + tile.dop_filename, local_file)
    return local_file


def ensure_lidar(tile: Tile, paths: PipelinePaths) -> Path:
    testdata_file = paths.testdata_dir / tile.lidar_filename
    if testdata_file.exists():
        return testdata_file

    local_file = paths.lidar_download_dir / tile.lidar_filename
    if not local_file.exists():
        print(f"Downloading LiDAR {tile.lidar_filename} to {local_file} ...")
        download_file(LIDAR_BASE_URL + tile.lidar_filename, local_file)
    return local_file

