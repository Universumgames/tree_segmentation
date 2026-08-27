# tile_processor

`tile_processor` is the data-acquisition and exploration toolkit that sits upstream of the
training pipeline in [`src/`](../src). It downloads aerial orthophoto (DOP) and airborne LiDAR
tiles published as open data by **Geobasis NRW**, renders them into inspectable preview images,
cuts those previews into fixed-size patches, and includes a small web UI plus a handful of
research scripts that were used to prototype vegetation/tree masking before the final NDVI +
nDOM based dataset (documented in the root `README.md`) was built in QGIS.

It does **not** produce the final multichannel training patches used by the models in this
submission — it produces the raw RGB/Infrared/RGBI/RGB+LiDAR previews and exploratory vegetation
masks that informed that later, QGIS-based workflow.

## Table of contents

- [Contents](#contents)
- [What it does](#what-it-does)
- [Data source](#data-source)
- [Requirements](#requirements)
- [Directory / path configuration](#directory--path-configuration)
- [CLI usage](#cli-usage)
- [Tile selector web app](#tile-selector-web-app)
- [Vegetation / tree masking (`tree_segmentation/`)](#vegetation--tree-masking-tree_segmentation)
- [Other scratch / experimental scripts](#other-scratch--experimental-scripts)
- [Known limitations](#known-limitations)

## Contents

```text
tile_processor/
├── cli.py                     # Main entry point: python -m tile_processor.cli
├── config.py                  # Paths + processing config, source URLs
├── models.py                  # Tile / TileMetadata / RenderMode dataclasses & enum
├── pipeline.py                # Orchestrates select -> download -> render -> patch
├── coordinateTransformer.py   # EPSG:25832 <-> EPSG:4326 helpers (pyproj)
├── color_helper.py            # HSL -> HSV conversion helper
├── augmentation.py            # Standalone CLI: offline raster augmentation of .jp2 files
├── date_range.py              # Scratch script: plots tile capture-date distribution
│
├── loading/
│   ├── metadata.py            # Parses the DOP metadata CSV into Tile objects, tile selection/filtering
│   ├── assets.py               # Ensures a tile's DOP/LiDAR files exist locally (download-on-demand)
│   ├── download.py             # Plain streaming HTTP downloader
│   └── dl_lidar.py             # Thin wrapper: `python tile_processor/loading/dl_lidar.py` -> cli.main()
│
├── processing/
│   ├── renderers.py            # Builds RGB / Infrared / RGBI / RGB+LiDAR preview images
│   ├── patches.py              # Slices a rendered image into fixed-size PNG patches
│   ├── image_ops.py            # Percentile stretch to uint8, saturation adjustment, image writing
│   ├── laz_loader.py           # Rasterizes a LAZ point cloud into a normalized height image
│   ├── laz_grid.py             # Resizes a rasterized height grid to a target image size
│   ├── jp2_loader.py           # Standalone JP2Image class (RGB/IR split, CSV + .j2w metadata)
│   ├── load_dusseldorf_examples.py  # Thin wrapper: also just calls cli.main()
│   └── experiments/             # Ad hoc, GUI-based exploration scripts (see below)
│
├── tile_selector/
│   ├── tile_selector.py         # Flask app: map-based tile browser & downloader
│   ├── templates/index.html
│   └── static/app.js            # Leaflet map, draw-a-box tile search, download trigger
│
└── tree_segmentation/
    ├── masking.py                # vegetation_masking() and laz_similarity_area_mask()
    └── experiments/               # HSV/LAZ exploration scripts + their own README of findings
```

## What it does

1. **Discovers tiles** from the NRW DOP metadata catalog (a semicolon-separated CSV export from
   the Geobasis NRW open data portal), optionally filtered by city or explicit tile IDs.
2. **Downloads** the matching orthophoto (`.jp2`, 4-band RGBI) and, where needed, the matching
   LiDAR point cloud (`.laz`) for each tile — checking a local `testdata/` cache first, then a
   download cache, before hitting the network.
3. **Renders** each tile into one or more human-viewable preview images: true-color RGB,
   grayscale infrared, a false-color RGBI composite, or an RGB image blended with a
   LiDAR-derived height map.
4. **Cuts** each rendered preview into fixed-size, zero-padded PNG patches for downstream use.
5. Provides a **web-based map UI** to visually pick which tiles to download by drawing a
   rectangle over an OpenStreetMap basemap.
6. Provides **exploratory vegetation/tree masking** utilities (HSV/RGB color thresholding on the
   orthophoto, height-similarity blob detection on the LiDAR raster) plus a documented set of
   throwaway scripts that tried different heuristics — see
   [`tree_segmentation/experiments/README.md`](tree_segmentation/experiments/README.md).

## Data source

Tiles are pulled from the public Geobasis NRW OpenGeodata portal:

- DOP (10 cm RGBI orthophoto, JP2): `https://www.opengeodata.nrw.de/produkte/geobasis/lusat/akt/dop/dop_jp2_f10/`
- LiDAR (LAS/LAZ point cloud): `https://www.opengeodata.nrw.de/produkte/geobasis/hm/3dm_l_las/3dm_l_las/`

No API key or authentication is required — this is open data, downloaded via plain HTTP GET
(see `loading/download.py`). Both base URLs are defined in `config.py`.

You additionally need the **DOP tile metadata CSV** (`dop_nw.csv`) from the same portal — it
lists every tile's filename, capture date, sensor, ground sample distance, and bounding
coordinates. This file is **not included** in this submission; `data/` here only contains the
prepared `multichannel_tcd` training dataset used by `src/`. Download the metadata CSV yourself
and place it where `config.py` expects it (see below), or point `PipelinePaths` at wherever you
put it.

## Requirements

Everything needed is already in the repository root `requirements.txt` (`rasterio`, `laspy`,
`opencv-python`, `pandas`, `pyproj`, `requests`, `flask`, `matplotlib`, `numpy`). A few notes
specific to this package:

- **Python 3.11+** is required (`models.py` uses `enum.StrEnum`).
- `rasterio` must be built with **JP2/OpenJPEG** support to read the `.jp2` orthophotos.
- `laspy` needs a LAZ backend (e.g. `pip install laspy[lazrs]`) to decompress `.laz` point clouds.
- The GUI/experiment scripts under `processing/experiments/` and
  `tree_segmentation/experiments/` use `cv2.imshow`/trackbars and therefore need a display —
  they won't run in a headless environment.

Install from the repo root:

```bash
pip install -r requirements.txt
```

## Directory / path configuration

Paths and processing defaults live in `config.py` (`PipelinePaths`, `ProcessingConfig`),
resolved relative to the repository root:

| Path | Default | Purpose |
|---|---|---|
| `dop_metadata_csv` | `testdata/dop_nw.csv` | The DOP tile metadata CSV described above |
| `testdata_dir` | `testdata/` | Optional local cache checked *before* downloading anything |
| `dop_download_dir` | `data/dop/` | Where downloaded `.jp2` files land |
| `lidar_download_dir` | `data/lidar/` | Where downloaded `.laz` files land |
| `render_output_dir` | `output/renders/` | Rendered preview PNGs, one subfolder per mode |
| `patch_output_dir` | `output/patches/` | Patch PNGs, one subfolder per mode |

`ProcessingConfig` controls `preview_size` (long-edge px of the rendered preview),
`patch_size` (px per patch tile), `create_patches` (on/off), and `overwrite` (re-render existing
outputs or skip them).

`tile_selector.py` reads this same path (via `PipelinePaths().dop_metadata_csv`), so the CLI/
pipeline and the web UI now always agree on where the metadata CSV lives.

## CLI usage

The main entry point is `tile_processor/cli.py`, run as a module from the repository root:

```bash
python -m tile_processor.cli --mode full --limit 5 --city düsseldorf
```

(`loading/dl_lidar.py` and `processing/load_dusseldorf_examples.py` are alternate, path-adjusting
wrapper scripts that just call the same `cli.main()` — run either as
`python tile_processor/loading/dl_lidar.py ...` if you prefer invoking a file directly instead of
`-m`.)

### Arguments

| Flag | Default | Description |
|---|---|---|
| `--mode` | `full` | One of `rgb`, `infrarot`, `rgbi`, `rgblidar`, `full`, `dl_only`. `full` renders `rgb`+`infrarot`+`rgbi`+`rgblidar` for each tile; `dl_only` downloads assets without rendering anything. |
| `--limit` | `10` | Maximum number of tiles to process after filtering. |
| `--city` | *(none)* | Filters tiles. A known preset name (`düsseldorf`/`duesseldorf`/`dusseldorf`) selects tiles within a fixed radius of the city center, sorted by distance; any other string is matched as a case-insensitive substring against the tile's `Bildflugnummer` (flight campaign name). |
| `--tile-id` | *(none)* | Restrict to one or more specific tile IDs, e.g. `32_342_5676_1_nw`. Repeatable. |
| `--preview-size` | `1200` | Long-edge pixel size of rendered previews (source is downsampled on read). |
| `--patch-size` | `400` | Pixel size (square) of each output patch. |
| `--no-patches` | off | Skip patch generation, only produce the rendered previews. |
| `--no-overwrite` | off | Skip re-rendering/re-patching outputs that already exist on disk. |

### Examples

Download and render all four modes for up to 5 Düsseldorf tiles, with 256 px patches:

```bash
python -m tile_processor.cli --mode full --city düsseldorf --limit 5 --patch-size 256
```

Just download the source `.jp2`/`.laz` files for specific tiles, no rendering:

```bash
python -m tile_processor.cli --mode dl_only --tile-id 32_342_5676_1_nw --tile-id 32_343_5676_1_nw
```

Render only the RGB+LiDAR overlay, without cutting it into patches:

```bash
python -m tile_processor.cli --mode rgblidar --city düsseldorf --limit 10 --no-patches
```

### What happens under the hood (`pipeline.py`)

1. `loading.metadata.load_dop_tiles` parses the metadata CSV into `Tile` objects (only rows whose
   `Kachelname` matches the expected `dop10rgbi_<tile_id>_<year>` pattern are kept).
2. `loading.metadata.select_tiles` applies the `--city` / `--tile-id` filters and `--limit`.
3. For each selected tile, `loading.assets.ensure_tile_assets` makes sure the `.jp2` (and, unless
   you're only doing a plain RGB/Infrared render, the `.laz`) file exists locally — checking
   `testdata/` first, then the download cache, then downloading from the NRW URLs above.
4. For each requested render mode, `processing.renderers.render_tile` produces a PNG:
   - `rgb` — bands 1–3, percentile-stretched to 8-bit.
   - `infrarot` — band 4 (near-infrared) only, percentile-stretched grayscale.
   - `rgbi` — bands 4/1/2 as a false-color composite (vegetation-highlighting).
   - `rgblidar` — the RGB render alpha-blended (65/35) with a Viridis-colormapped height map
     rasterized from the LiDAR point cloud (`processing.renderers.render_lidar`).
5. If patching is enabled, `processing.patches.create_patches` tiles each rendered PNG into
   `patch_size × patch_size` chunks (zero-padded at the right/bottom edge), written under
   `output/patches/<mode>/`.

> **Note on LiDAR downloads:** `ensure_tile_assets` currently evaluates
> `RenderMode.RGB_LIDAR or RenderMode.DL_ONLY in modes`, which — because `RenderMode.RGB_LIDAR` is
> always truthy — means the LiDAR file is fetched for *every* mode, not only `rgblidar`/`dl_only`.
> In practice this just means every processed tile also downloads its `.laz` file.

## Tile selector web app

`tile_selector/tile_selector.py` is a small Flask app for browsing tile coverage on a map and
queuing downloads visually instead of guessing tile IDs.

Run it from the repository root:

```bash
python tile_processor/tile_selector/tile_selector.py
```

This starts the Flask dev server (`debug=True`) at `http://127.0.0.1:5000/`. It reads the DOP
metadata CSV from the same `PipelinePaths().dop_metadata_csv` location (`testdata/dop_nw.csv`)
used by the CLI/pipeline.

What you can do in the UI:

- The map (Leaflet + OpenStreetMap tiles) shows a rectangle for the overall NRW DOP coverage
  area, fetched from `/bounds`.
- Draw a rectangle (leaflet-draw rectangle tool) over an area of interest. This posts the
  rectangle's WGS84 bounds to `/search`, which reprojects to EPSG:25832, finds all metadata tiles
  whose bounding box intersects the selection, and draws each as a colored, clickable rectangle
  on the map (color derived from a hash of the tile name; click for a popup with the tile name).
- The matched tile names are listed in a textarea, and a second textarea gives ready-to-paste
  `--tile-id <id>` CLI snippets for every match.
- **Locate me** toggles continuous geolocation tracking, recentering the map on your position.
- **Download tiles** posts the last-selected tile IDs to `/download`, which runs the pipeline in
  `dl_only` mode (limit 100) to fetch the raw `.jp2`/`.laz` files for those tiles without
  rendering anything.

## Vegetation / tree masking (`tree_segmentation/`)

`tree_segmentation/masking.py` holds two standalone masking utilities (not wired into the CLI
pipeline — call them directly from Python):

- **`vegetation_masking(tile, mode="hsv", mask_formula=None)`** — reads a `TileAssets`'s DOP file,
  boosts saturation, and thresholds either in RGB space (`green > 100, red < 100, blue < 100`) or
  HSV space (`35° < hue < 85°, value > 40`) to produce a vegetation mask. You can override both
  presets with a custom `mask_formula` callable that receives the RGB/HSV channels as keyword
  arguments and returns a boolean mask.
- **`laz_similarity_area_mask(heights, similarity=0.2, min_area=10, max_area=1e6, resolution=0.1, area_in_meters=False)`**
  — takes a rasterized LiDAR height image (e.g. from `processing.laz_loader.load_and_normalize_laz`),
  quantizes it into height bins, and keeps only connected components whose pixel (or m²) area
  falls within `[min_area, max_area]` — an attempt to isolate tree-crown-shaped blobs by height
  uniformity and size.

`tree_segmentation/experiments/` contains the interactive scripts that were used to explore these
ideas (`hsv_explorer.py`, `laz_explorer1.py`/`laz_explorer2.py`/`laz_explorer3.py`,
`combined_explorer.py`); each script's approach and findings are already documented in
[`tree_segmentation/experiments/README.md`](tree_segmentation/experiments/README.md) — read that
before touching this code, since it also records which approaches did *not* pan out.

## Other scratch / experimental scripts

These are exploratory scripts kept for reference; they are not part of the production pipeline,
require a GUI display, and often hardcode a relative path to a sample file under `testdata/`:

- `processing/experiments/color_grading.py` — interactive OpenCV trackbar tool for previewing
  saturation adjustment on a DOP tile.
- `processing/experiments/jp2_test.py` — quick RGB/IR split-and-display smoke test for reading a
  `.jp2` file.
- `processing/experiments/laz_test.py` — LiDAR rasterization experiment that also tries FFT-based
  directional artifact removal on the height raster.
- `processing/jp2_loader.py` — a self-contained `JP2Image` class (load, normalize, colormap IR,
  read metadata from the CSV or a `.j2w` world file) with its own `if __name__ == "__main__"`
  demo; superseded by `processing/renderers.py` for the actual pipeline.
- `date_range.py` — a top-level script (not a function) that plots the day-of-year distribution
  of tile capture dates from the metadata CSV; expects to be run from a subdirectory with the CSV
  at `../data/dop_nw.csv`.
- `augmentation.py` — a **separate, standalone CLI** (own `argparse`, own `main()`) for offline
  data augmentation of already-downloaded `.jp2` files, independent of the tile pipeline:

  ```bash
  python tile_processor/augmentation.py --input data/dop --output data/dop/augmented \
      --augmentations noise downsample flip_h flip_v rot90 rot180 rot270
  ```

  Each `.jp2` gets its own output subfolder containing one GeoTIFF per requested augmentation
  (Gaussian noise, 2× average-downsample, horizontal/vertical flip, 90/180/270° rotation), with
  the geotransform updated to stay correct for flips/downsampling (rotations by 90°/270° drop
  georeferencing since the result is no longer axis-aligned in the original CRS).

- `coordinateTransformer.py` — small `pyproj`-based helpers to convert between the German
  coordinate system (EPSG:25832, used throughout the metadata CSV) and geographic coordinates
  (EPSG:4326). `transformHeightFromGermanToHNN` is an unimplemented stub that always returns `-1`.
- `color_helper.py` — a single free-standing `hsl_to_hsv` conversion helper, not currently called
  from elsewhere in this package.

## Known limitations

- No automated tests; the interactive/GUI scripts must be verified by eye.
- `ensure_tile_assets` downloads the LiDAR file for every mode, not just the ones that use it
  (see the pipeline note above).
- Everything assumes the NRW/Geobasis coordinate reference system (EPSG:25832) and tile-naming
  scheme (`dop10rgbi_32_<east>_<north>_1_nw_<year>`); it will not work against other regions'
  open geodata portals without changes to `config.py` and `loading/metadata.py`.
