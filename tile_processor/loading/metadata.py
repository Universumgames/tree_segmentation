from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
import pandas as pd

from tile_processor.models import Tile, TileMetadata

TILE_ID_RE = re.compile(r"dop10rgbi_(?P<tile_id>32_\d+_\d+_1_nw)_\d{4}$")


@dataclass(frozen=True)
class CityPreset:
    center_east: float
    center_north: float
    radius_m: float


CITY_PRESETS = {
    # Approximate Düsseldorf center in EPSG:25832. Sorting by distance avoids
    # pulling rural tiles from the larger "Düsseldorf Kerpen" flight area first.
    "düsseldorf": CityPreset(center_east=342500, center_north=5676500, radius_m=9000),
    "duesseldorf": CityPreset(center_east=342500, center_north=5676500, radius_m=9000),
    "dusseldorf": CityPreset(center_east=342500, center_north=5676500, radius_m=9000),
}


def load_dop_tiles(metadata_csv: Path) -> list[Tile]:
    entries = pd.read_csv(metadata_csv, skiprows=5, delimiter=';')
    return [tile for _, entry in entries.iterrows() if (tile := tile_from_row(entry)) is not None]


def tile_from_row(entry) -> Tile | None:
    dop_name = entry["Kachelname"]
    match = TILE_ID_RE.match(dop_name)
    if not match:
        return None

    tile_id = match.group("tile_id")
    metadata = TileMetadata(
        Kachelname=entry["Kachelname"],
        Erfassungsmethode=int(entry["Erfassungsmethode"]),
        Aktualitaet=date.fromisoformat(entry["Aktualitaet"]),
        Bildflugnummer=entry["Bildflugnummer"],
        Kamera_Sensor=entry["Kamera_Sensor"],
        Bodenpixelgroesse=float(entry["Bodenpixelgroesse"]),
        Spektralkanaele=entry["Spektralkanaele"],
        Koordinatenreferenzsystem_Lage=int(entry["Koordinatenreferenzsystem_Lage"]),
        Koordinatenreferenzsystem_Hoehe=int(entry["Koordinatenreferenzsystem_Hoehe"]),
        Bezugsflaeche=entry["Bezugsflaeche"],
        Koordinatenursprung_East=int(entry["Koordinatenursprung_East"]),
        Koordinatenursprung_North=int(entry["Koordinatenursprung_North"]),
        Anzahl_Spalten=int(entry["Anzahl_Spalten"]),
        Anzahl_Zeilen=int(entry["Anzahl_Zeilen"]),
        Farbtiefe=int(entry["Farbtiefe"]),
        Standardabweichung=float(entry["Standardabweichung"]),
        Dateiformat=entry["Dateiformat"],
        Hintergrund=int(entry["Hintergrund"]),
        Quelldatenqualitaet=int(entry["Quelldatenqualitaet"]),
        Kompression=int(entry["Kompression"]),
        Komprimierung=entry["Komprimierung"],
        Belaubungszustand=int(entry["Belaubungszustand"]),
        Bemerkungen=entry["Bemerkungen"],
    )
    return Tile(
        tile_id=tile_id,
        dop_name=dop_name,
        dop_filename=f"{dop_name}.jp2",
        lidar_filename=f"3dm_{tile_id}.laz",
        metadata=metadata,
    )


def select_tiles(
    tiles: list[Tile],
    *,
    limit: int,
    city: str | None = None,
    tile_ids: list[str] | None = None,
) -> list[Tile]:
    selected = tiles

    if city:
        selected = select_city_tiles(selected, city)

    if tile_ids:
        requested = set(tile_ids)
        selected = [tile for tile in selected if tile.tile_id in requested]

    return selected[:limit]


def select_city_tiles(tiles: list[Tile], city: str) -> list[Tile]:
    city_key = city.casefold()
    if city_key in CITY_PRESETS:
        return select_by_city_preset(tiles, CITY_PRESETS[city_key])

    return [
        tile
        for tile in tiles
        if city_key in tile.metadata.Bildflugnummer.casefold()
    ]


def select_by_city_preset(tiles: list[Tile], preset: CityPreset) -> list[Tile]:
    candidates = [
        (distance_to_preset(tile, preset), tile)
        for tile in tiles
        if distance_to_preset(tile, preset) <= preset.radius_m
    ]
    candidates.sort(key=lambda item: item[0])
    return [tile for _, tile in candidates]


def distance_to_preset(tile: Tile, preset: CityPreset) -> float:
    east = float(tile.metadata.Koordinatenursprung_East) + 500
    north = float(tile.metadata.Koordinatenursprung_North) + 500
    return ((east - preset.center_east) ** 2 + (north - preset.center_north) ** 2) ** 0.5
