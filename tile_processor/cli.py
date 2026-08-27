from __future__ import annotations

import argparse

from tile_processor.config import PipelinePaths, ProcessingConfig
from tile_processor.models import RENDER_MODES, RenderMode
from tile_processor.pipeline import run_pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Download and process NRW DOP/LiDAR image tiles.")
    parser.add_argument("--mode", choices=RENDER_MODES, default=RenderMode.FULL.value)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--city", default=None, help="Optional filter for Bildflugnummer, e.g. Düsseldorf.")
    parser.add_argument(
        "--tile-id",
        action="append",
        dest="tile_ids",
        help="Process a specific tile id, e.g. 32_342_5676_1_nw. Can be used multiple times.",
    )
    parser.add_argument("--preview-size", type=int, default=1200)
    parser.add_argument("--patch-size", type=int, default=400)
    parser.add_argument("--no-patches", action="store_true")
    parser.add_argument("--no-overwrite", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    print(args)
    result = run_pipeline(
        mode=RenderMode(args.mode),
        limit=args.limit,
        city=args.city,
        tile_ids=args.tile_ids,
        paths=PipelinePaths(),
        config=ProcessingConfig(
            preview_size=args.preview_size,
            patch_size=args.patch_size,
            create_patches=not args.no_patches,
            overwrite=not args.no_overwrite,
        ),
    )

    print("\nDone.")
    print(f"Rendered images: {len(result.rendered_images)}")
    print(f"Patches: {result.patch_count}")


if __name__ == "__main__":
    main()

