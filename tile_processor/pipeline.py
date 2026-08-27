from __future__ import annotations

from dataclasses import dataclass

from tile_processor.config import PipelinePaths, ProcessingConfig
from tile_processor.loading.assets import ensure_tile_assets
from tile_processor.loading.metadata import load_dop_tiles, select_tiles
from tile_processor.models import RenderMode, RenderedImage, expand_modes
from tile_processor.processing.patches import create_patches
from tile_processor.processing.renderers import render_tile


@dataclass(frozen=True)
class PipelineResult:
    rendered_images: list[RenderedImage]
    patch_count: int


def run_pipeline(
    *,
    mode: RenderMode = RenderMode.FULL,
    limit: int = 10,
    city: str | None = None,
    tile_ids: list[str] | None = None,
    paths: PipelinePaths | None = None,
    config: ProcessingConfig | None = None,
) -> PipelineResult:
    paths = paths or PipelinePaths()
    config = config or ProcessingConfig()
    modes = expand_modes(mode)

    tiles = select_tiles(
        load_dop_tiles(paths.dop_metadata_csv),
        limit=limit,
        city=city,
        tile_ids=tile_ids,
    )
    if not tiles:
        raise ValueError("No tiles selected. Check --city, --tile-id, and --limit.")

    rendered_images: list[RenderedImage] = []
    patch_count = 0

    for index, tile in enumerate(tiles, start=1):
        assets = ensure_tile_assets(tile, paths, modes)
        if mode == RenderMode.DL_ONLY:
            continue
        for render_mode in modes:
            image_file = render_tile(assets, render_mode, paths.render_output_dir, config, index)
            rendered_images.append(RenderedImage(tile=tile, mode=render_mode, image_file=image_file))

            if config.create_patches:
                patch_dir = paths.patch_output_dir / render_mode.value
                patch_count += len(create_patches(image_file, patch_dir, config.patch_size))

        print(f"Processed {index:04d}: {tile.dop_name}")

    return PipelineResult(rendered_images=rendered_images, patch_count=patch_count)

