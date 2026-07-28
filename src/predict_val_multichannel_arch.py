from pathlib import Path
import argparse

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import segmentation_models_pytorch as smp


def create_model(arch, encoder):
    arch = arch.lower()

    if arch == "unet":
        return smp.Unet(
            encoder_name=encoder,
            encoder_weights=None,
            in_channels=5,
            classes=1,
            activation=None,
        )

    if arch == "segformer":
        return smp.Segformer(
            encoder_name=encoder,
            encoder_weights=None,
            in_channels=5,
            classes=1,
            activation=None,
        )

    raise ValueError(f"Unknown architecture: {arch}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", required=True, choices=["unet", "segformer"])
    parser.add_argument("--encoder", default="mit_b0")
    parser.add_argument("--model", required=True)
    parser.add_argument("--base", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--threshold", type=float, default=0.5)

    args = parser.parse_args()

    model_path = Path(args.model)
    base_dir = Path(args.base)
    output_dir = Path(args.out)
    threshold = args.threshold

    rgb_dir = base_dir / "rgb"
    ndvi_dir = base_dir / "ndvi"
    ndom_dir = base_dir / "ndom"

    output_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    print(f"Architecture: {args.arch}")
    print(f"Encoder: {args.encoder}")
    print(f"Model: {model_path}")
    print(f"Input: {base_dir}")
    print(f"Output: {output_dir}")
    print(f"Threshold: {threshold}")

    model = create_model(args.arch, args.encoder)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    model.eval()

    rgb_paths = sorted(rgb_dir.glob("*.png"))

    for rgb_path in rgb_paths:
        stem = rgb_path.stem

        ndvi_path = ndvi_dir / f"{stem}.png"
        ndom_path = ndom_dir / f"{stem}.png"

        if not ndvi_path.exists():
            print(f"Missing NDVI: {stem}")
            continue

        if not ndom_path.exists():
            print(f"Missing nDOM: {stem}")
            continue

        rgb = cv2.imread(str(rgb_path))
        ndvi = cv2.imread(str(ndvi_path), cv2.IMREAD_GRAYSCALE)
        ndom = cv2.imread(str(ndom_path), cv2.IMREAD_GRAYSCALE)

        if rgb is None:
            print(f"Could not read RGB: {rgb_path}")
            continue

        if ndvi is None:
            print(f"Could not read NDVI: {ndvi_path}")
            continue

        if ndom is None:
            print(f"Could not read nDOM: {ndom_path}")
            continue

        rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)

        rgb = rgb.astype(np.float32) / 255.0
        ndvi = ndvi.astype(np.float32) / 255.0
        ndom = ndom.astype(np.float32) / 255.0

        image = np.dstack([rgb, ndvi, ndom])
        tensor = np.transpose(image, (2, 0, 1))
        tensor = torch.tensor(tensor, dtype=torch.float32).unsqueeze(0).to(device)

        with torch.no_grad():
            prediction = model(tensor)

            if prediction.shape[-2:] != tensor.shape[-2:]:
                prediction = F.interpolate(
                    prediction,
                    size=tensor.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )

            prediction = torch.sigmoid(prediction)
            prediction = prediction.squeeze().cpu().numpy()

        prediction_binary = (prediction > threshold).astype(np.uint8) * 255

        output_path = output_dir / f"{stem}_prediction.png"
        cv2.imwrite(str(output_path), prediction_binary)

    print("Prediction finished.")


if __name__ == "__main__":
    main()