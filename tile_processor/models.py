from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from datetime import date
from pathlib import Path


class RenderMode(StrEnum):
    RGB = "rgb"
    INFRARED = "infrarot"
    RGBI = "rgbi"
    RGB_LIDAR = "rgblidar"
    FULL = "full"
    DL_ONLY = "dl_only"


RENDER_MODES = tuple(mode.value for mode in RenderMode)


def expand_modes(mode: RenderMode) -> tuple[RenderMode, ...]:
    if mode is RenderMode.FULL:
        return (
            RenderMode.RGB,
            RenderMode.INFRARED,
            RenderMode.RGBI,
            RenderMode.RGB_LIDAR,
        )
    return (mode,)


@dataclass(frozen=True)
class Tile:
    tile_id: str
    dop_name: str
    dop_filename: str
    lidar_filename: str
    metadata: TileMetadata

@dataclass(frozen=True)
class TileMetadata:
    Kachelname: str
    Erfassungsmethode: int
    Aktualitaet: date
    Bildflugnummer: str
    Kamera_Sensor: str
    Bodenpixelgroesse: float
    Spektralkanaele: str
    Koordinatenreferenzsystem_Lage: int
    Koordinatenreferenzsystem_Hoehe: int
    Bezugsflaeche: str
    Koordinatenursprung_East: int
    Koordinatenursprung_North: int
    Anzahl_Spalten: int
    Anzahl_Zeilen: int
    Farbtiefe: int
    Standardabweichung: float
    Dateiformat: str
    Hintergrund: int
    Quelldatenqualitaet: int
    Kompression: int
    Komprimierung: str
    Belaubungszustand: int
    Bemerkungen: str


@dataclass(frozen=True)
class TileAssets:
    tile: Tile
    dop_file: Path
    lidar_file: Path | None


@dataclass(frozen=True)
class RenderedImage:
    tile: Tile
    mode: RenderMode
    image_file: Path

