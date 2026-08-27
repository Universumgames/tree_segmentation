from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DOP_BASE_URL = "https://www.opengeodata.nrw.de/produkte/geobasis/lusat/akt/dop/dop_jp2_f10/"
LIDAR_BASE_URL = "https://www.opengeodata.nrw.de/produkte/geobasis/hm/3dm_l_las/3dm_l_las/"


@dataclass(frozen=True)
class PipelinePaths:
    dop_metadata_csv: Path = PROJECT_ROOT / "testdata/dop_nw.csv"
    testdata_dir: Path = PROJECT_ROOT / "testdata"
    dop_download_dir: Path = PROJECT_ROOT / "data/dop"
    lidar_download_dir: Path = PROJECT_ROOT / "data/lidar"
    render_output_dir: Path = PROJECT_ROOT / "output/renders"
    patch_output_dir: Path = PROJECT_ROOT / "output/patches"


@dataclass(frozen=True)
class ProcessingConfig:
    preview_size: int = 1200
    patch_size: int = 256
    create_patches: bool = True
    overwrite: bool = True

