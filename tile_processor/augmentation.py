import argparse
from collections.abc import Callable
from pathlib import Path

import numpy as np
import rasterio
import rasterio.warp
from rasterio.enums import Resampling
from rasterio.transform import Affine

AugFn = Callable[[np.ndarray, dict, Path], None]


def load_jp2(path: Path) -> tuple[np.ndarray, dict]:
    with rasterio.open(path) as src:
        data = src.read()
        profile = src.profile.copy()
    return data, profile


def save_tif(data: np.ndarray, profile: dict, out_path: Path) -> None:
    p = profile.copy()
    p.update(
        driver="GTiff",
        count=data.shape[0],
        height=data.shape[1],
        width=data.shape[2],
        dtype=data.dtype,
    )
    with rasterio.open(out_path, "w", **p) as dst:
        dst.write(data)


def augment_noise(data: np.ndarray, profile: dict, out_path: Path, std: float = 10.0) -> None:
    max_val: int = np.iinfo(data.dtype).max  # type: ignore[assignment]
    noisy: np.ndarray = data.astype(np.float32) + np.random.normal(0, std, data.shape).astype(np.float32)
    clipped: np.ndarray = np.clip(noisy, 0, max_val)  # type: ignore[assignment]
    save_tif(clipped.astype(data.dtype), profile, out_path)


def augment_downsample(data: np.ndarray, profile: dict, out_path: Path, factor: int = 2) -> None:
    new_h = data.shape[1] // factor
    new_w = data.shape[2] // factor
    src_transform: Affine = profile.get("transform") or Affine.identity()
    new_transform = Affine(
        src_transform.a * factor,
        src_transform.b,
        src_transform.c,
        src_transform.d,
        src_transform.e * factor,
        src_transform.f,
    )
    bands = []
    for b in range(data.shape[0]):
        dst_band = np.empty((new_h, new_w), dtype=data.dtype)
        rasterio.warp.reproject(
            data[b],
            dst_band,
            src_transform=src_transform,
            src_crs=profile.get("crs"),
            dst_transform=new_transform,
            dst_crs=profile.get("crs"),
            resampling=Resampling.average,
        )
        bands.append(dst_band)
    downsampled = np.stack(bands)
    p = profile.copy()
    p["transform"] = new_transform
    save_tif(downsampled, p, out_path)


def augment_flip_horizontal(data: np.ndarray, profile: dict, out_path: Path) -> None:
    flipped = data[:, :, ::-1].copy()
    src_transform: Affine = profile.get("transform") or Affine.identity()
    cols = data.shape[2]
    new_transform = Affine(
        -src_transform.a, src_transform.b, src_transform.c + cols * src_transform.a,
        src_transform.d, src_transform.e, src_transform.f,
    )
    p = profile.copy()
    p["transform"] = new_transform
    save_tif(flipped, p, out_path)


def augment_flip_vertical(data: np.ndarray, profile: dict, out_path: Path) -> None:
    flipped = data[:, ::-1, :].copy()
    src_transform: Affine = profile.get("transform") or Affine.identity()
    rows = data.shape[1]
    new_transform = Affine(
        src_transform.a, src_transform.b, src_transform.c,
        src_transform.d, -src_transform.e, src_transform.f + rows * src_transform.e,
    )
    p = profile.copy()
    p["transform"] = new_transform
    save_tif(flipped, p, out_path)


def augment_rotate90(data: np.ndarray, profile: dict, out_path: Path, k: int = 1) -> None:
    rotated = np.rot90(data, k=k, axes=(1, 2)).copy()
    p = profile.copy()
    p["height"] = rotated.shape[1]
    p["width"] = rotated.shape[2]
    # Geotransform is dropped for k=1/3 rotations (no longer axis-aligned)
    if k == 2:
        src_transform: Affine = profile.get("transform") or Affine.identity()
        rows, cols = data.shape[1], data.shape[2]
        p["transform"] = Affine(
            -src_transform.a, src_transform.b, src_transform.c + cols * src_transform.a,
            src_transform.d, -src_transform.e, src_transform.f + rows * src_transform.e,
        )
    save_tif(rotated, p, out_path)


AUGMENTATIONS: dict[str, tuple[str, AugFn]] = {
    "noise":      ("_noise",       augment_noise),
    "downsample": ("_downsample2x", augment_downsample),
    "flip_h":     ("_flip_h",      augment_flip_horizontal),
    "flip_v":     ("_flip_v",      augment_flip_vertical),
    "rot90":      ("_rot90",       lambda d, p, o: augment_rotate90(d, p, o, k=1)),
    "rot180":     ("_rot180",      lambda d, p, o: augment_rotate90(d, p, o, k=2)),
    "rot270":     ("_rot270",      lambda d, p, o: augment_rotate90(d, p, o, k=3)),
}


def augment_file(jp2_path: Path, base_out_dir: Path, augmentations: list[str]) -> None:
    print(f"Loading {jp2_path.name} ...")
    data, profile = load_jp2(jp2_path)
    stem = jp2_path.stem
    out_dir = base_out_dir / stem
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in augmentations:
        suffix, fn = AUGMENTATIONS[name]
        out_path = out_dir / f"{stem}{suffix}.tif"
        print(f"  -> {out_path.relative_to(base_out_dir.parent)}")
        fn(data, profile, out_path)  # type: ignore[operator]


def main() -> None:
    parser = argparse.ArgumentParser(description="Augment JP2 DOP images")
    parser.add_argument("--input", default="../data/dop", help="Directory containing .jp2 files")
    parser.add_argument(
        "--output",
        default="data/dop/augmented",
        help="Output base directory (each source file gets its own subfolder)",
    )
    parser.add_argument(
        "--augmentations",
        nargs="+",
        choices=list(AUGMENTATIONS),
        default=list(AUGMENTATIONS),
        help="Which augmentations to apply (default: all)",
    )
    args = parser.parse_args()

    in_dir = Path(args.input)
    out_dir = Path(args.output)

    jp2_files = sorted(in_dir.glob("*.jp2"))
    if not jp2_files:
        print(f"No .jp2 files found in {in_dir}")
        return

    print(f"Found {len(jp2_files)} JP2 file(s). Output: {out_dir}  Augmentations: {args.augmentations}")
    for jp2_path in jp2_files:
        augment_file(jp2_path, out_dir, args.augmentations)

    print("Done.")


if __name__ == "__main__":
    main()
