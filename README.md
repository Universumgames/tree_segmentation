# Multichannel Tree Segmentation with U-Net and SegFormer

This submission contains the code, prepared dataset, model checkpoints, and evaluation outputs used for the final multichannel tree-segmentation experiments.

The final models use five input channels:

- RGB
- NDVI
- normalized Digital Object Model (nDOM)

The task is binary semantic segmentation:

- tree
- non-tree

Two final model configurations are included:

| Model | Architecture | Encoder |
|---|---|---|
| M5 | U-Net | EfficientNet-B3 |
| S2 | SegFormer | MiT-B3 |

The prepared patch dataset and the provided checkpoints correspond to the final experiments described in the project report.

---

## 1. Repository Structure

```text
TREE_SEGMENTATION_SUBMISSION/
├── README.md
├── requirements.txt
│
├── data/
│   └── multichannel_tcd/
│       ├── annotations/
│       │   ├── masks/                 # rasterized binary tree/non-tree masks
│       │   └── polygons/              # original QGIS vector annotations
│       │
│       ├── derived/
│       │   └── ndvi/                  # NDVI GeoTIFFs computed from DOP red/NIR bands (§13)
│       │
│       ├── patches_5728_5770.zip      # Git LFS archive of the exact prepared train/val patch set
│       │   ├── train/
│       │   │   ├── rgb/
│       │   │   ├── ndvi/
│       │   │   ├── ndom/
│       │   │   └── masks/
│       │   └── val/
│       │       ├── rgb/
│       │       ├── ndvi/
│       │       ├── ndom/
│       │       └── masks/
│       │
│       └── raw/
│           ├── dop/                   # source RGBI orthophoto tiles (.jp2)
│           └── ndom/                  # source LiDAR-derived normalized DOM tiles (.tif)
│
├── models/
│   ├── m5_unet_best.pth               # final M5 checkpoint: U-Net, EfficientNet-B3 encoder
│   └── s2_segformer_best.pth          # final S2 checkpoint: SegFormer, MiT-B3 encoder
│
├── outputs/
│   └── head_to_head/                  # per-model validation predictions + evaluation_head_to_head.csv
│       ├── m4_unet_resnet34_imagenet_clean/
│       │   └── val_predictions/
│       ├── m5_unet_efficientnet_b3_imagenet_clean/
│       │   └── val_predictions/
│       ├── s1_segformer_mit_b0_imagenet_clean/
│       │   └── val_predictions/
│       └── s2_segformer_mit_b3_imagenet_clean/
│           └── val_predictions/
│
├── src/                                            # training, inference & evaluation code (§1.1)
│   ├── binarize_mask.py                            # rasterized mask -> binary uint8 GeoTIFF (§14)
│   ├── create_training_patches_multichannel.py     # cuts aligned RGB/NDVI/nDOM/mask patches (§15)
│   ├── train_unet_multichannel.py                  # trains M5: U-Net, EfficientNet-B3 (§11)
│   ├── train_segformer_multichannel.py             # trains S2: SegFormer, MiT-B3 (§12)
│   ├── predict_val_multichannel_arch.py            # CLI: run a checkpoint over the val patch set (§6, §7)
│   ├── predict_full_tile_multichannel.py           # sliding-window inference on a full tile (§8-10)
│   └── evaluate_head_to_head.py                    # scores all models' val predictions vs. ground truth (§5)
│
└── tile_processor/                    # upstream data-acquisition/exploration toolkit (§1.2)
    ├── cli.py                         # main entry point: python -m tile_processor.cli
    ├── config.py                      # paths + processing config, source URLs
    ├── loading/                       # tile metadata parsing & DOP/LiDAR download
    ├── processing/                    # rendering, patching, LiDAR rasterization
    ├── tile_selector/                 # Flask map UI for picking tiles to download
    └── tree_segmentation/             # exploratory HSV/LiDAR vegetation-masking scripts
```

### 1.1 `src/` — Training, Inference, and Evaluation

This is the code that actually produces the submitted models and results (purposes above). Every
script is a plain, sequential program with a small "config-box" of hardcoded paths/hyperparameters
near the top (rather than a CLI) — edit those constants before running, unless a script exposes
`argparse` flags instead, as `predict_val_multichannel_arch.py` does (`--arch`, `--encoder`,
`--model`, `--base`, `--out`, `--threshold`).

All five channels (RGB, NDVI, nDOM) and the training/inference/evaluation logic assume the
prepared `data/multichannel_tcd/patches_5728_5770/` dataset layout described in the rest of this
README.

### 1.2 `tile_processor/` — Data Acquisition & Exploration Toolkit

`tile_processor` is a separate, upstream toolkit that sits *before* `src/` in the overall
workflow. It downloads DOP orthophoto and LiDAR tiles from the Geobasis NRW open data portal,
renders/patches preview imagery, provides a small Flask map UI for picking tiles, and contains
the exploratory HSV/LiDAR vegetation-masking scripts that were used to prototype tree masking
before the project settled on the QGIS-based NDVI + nDOM workflow that actually produced
`data/multichannel_tcd/`.

It is **not** required to reproduce the submitted evaluation or retrain M5/S2 — the prepared
patch dataset and checkpoints already cover that. It's included to document how the raw source
imagery was explored and staged.

Full documentation — CLI usage, configuration, the tile-selector web app, and the masking
experiments — lives in **[`tile_processor/README.md`](tile_processor/README.md)**; consult it
directly before working with this directory.

---

## 2. Environment Setup

The experiments were conducted in a Conda environment named `tcd`.

Tested Python version: 3.9.25

Create and activate the Conda environment:

```powershell
conda create -n tcd python=3.9.25 -y
conda activate tcd
python -m pip install --upgrade pip
```

### Tested NVIDIA GPU Configuration

The reported experiments used PyTorch 2.5.1 with CUDA 12.1.

To reproduce the tested GPU environment, install the corresponding PyTorch build first:

```powershell
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
```

Then install the remaining dependencies:

```powershell
pip install -r requirements.txt
```

### CPU-Only Installation

For systems without a compatible NVIDIA GPU, install the CPU build instead:

```powershell
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

The provided checkpoints can also be evaluated on the CPU, although training and full-tile inference will be considerably slower.

For other CUDA configurations, install the corresponding PyTorch 2.5.1 build before installing the remaining dependencies.

The code automatically uses CUDA when a compatible GPU and CUDA-enabled PyTorch installation are available. Otherwise, it uses the CPU.

Main dependencies include:

- PyTorch
- segmentation-models-pytorch
- rasterio
- OpenCV
- NumPy

All commands in this README should be executed from the repository root:

```text
TREE_SEGMENTATION_SUBMISSION/
```

---

## 3. Important Note About Paths

Most scripts contain a configuration section with fixed paths at the beginning of the file.

Before running a script, verify that these paths match the repository structure. The paths used for the submitted files are documented below.

The prepared validation dataset and the included prediction masks allow the quantitative evaluation to be executed directly without retraining the models.

---

# Quick Start

## 4. Extract the Prepared Patch Dataset

The exact prepared training and validation dataset is provided as a Git LFS archive:

```text
data/multichannel_tcd/patches_5728_5770.zip
```

Before running training, validation prediction, or evaluation, extract the archive from the repository root:

```powershell
Expand-Archive `
  -Path data/multichannel_tcd/patches_5728_5770.zip `
  -DestinationPath data/multichannel_tcd `
  -Force
```

The resulting structure must be:

```text
data/multichannel_tcd/patches_5728_5770/
├── train/
│   ├── rgb/
│   ├── ndvi/
│   ├── ndom/
│   └── masks/
└── val/
    ├── rgb/
    ├── ndvi/
    ├── ndom/
    └── masks/
```

The extracted directory is excluded from Git because the archive contains the exact submitted dataset.

## 5. Reproduce the Submitted Quantitative Evaluation

The final validation data are located in:

```text
data/multichannel_tcd/patches_5728_5770/val/
```

Each validation sample consists of files with the same filename stem in:

```text
rgb/
ndvi/
ndom/
masks/
```

Prediction masks for M4, S1, M5, and S2 are already included in:

```text
outputs/head_to_head/
```

Therefore, the submitted quantitative evaluation can be reproduced directly by running:

```powershell
python src/evaluate_head_to_head.py
```

The script compares the submitted prediction masks against:

```text
data/multichannel_tcd/patches_5728_5770/val/masks/
```

It calculates:

- patch-wise mean Dice/F1
- patch-wise mean IoU
- patch-wise mean precision
- patch-wise mean recall
- patch-wise mean pixel accuracy
- global Dice/F1
- global IoU
- global precision
- global recall
- global Matthews Correlation Coefficient
- global pixel accuracy
- TP, FP, FN, and TN

The resulting CSV file is written to:

```text
outputs/head_to_head/evaluation_head_to_head.csv
```

---

## 6. Regenerate Validation Predictions for M5

Run:

```powershell
python src/predict_val_multichannel_arch.py `
  --arch unet `
  --encoder efficientnet-b3 `
  --model models/m5_unet_best.pth `
  --base data/multichannel_tcd/patches_5728_5770/val `
  --out outputs/head_to_head/m5_unet_efficientnet_b3_imagenet_clean/val_predictions `
  --threshold 0.5
```

The resulting binary prediction masks are written to:

```text
outputs/head_to_head/m5_unet_efficientnet_b3_imagenet_clean/val_predictions/
```

---

## 7. Regenerate Validation Predictions for S2

Run:

```powershell
python src/predict_val_multichannel_arch.py `
  --arch segformer `
  --encoder mit_b3 `
  --model models/s2_segformer_best.pth `
  --base data/multichannel_tcd/patches_5728_5770/val `
  --out outputs/head_to_head/s2_segformer_mit_b3_imagenet_clean/val_predictions `
  --threshold 0.5
```

The resulting binary prediction masks are written to:

```text
outputs/head_to_head/s2_segformer_mit_b3_imagenet_clean/val_predictions/
```

After regenerating the predictions, run:

```powershell
python src/evaluate_head_to_head.py
```

---

# Full-Tile Inference

## 8. General Full-Tile Prediction Workflow

The script:

```text
src/predict_full_tile_multichannel.py
```

performs sliding-window inference on a complete aerial-image tile.

The default configuration uses:

```python
PATCH_SIZE = 256
STRIDE = 128
THRESHOLD = 0.5
```

Overlapping predictions are averaged before thresholding.

Before running the script, configure the following paths:

```python
RGB_PATH = Path("data/multichannel_tcd/raw/dop/<DOP_FILE>.jp2")
NDVI_PATH = Path("data/multichannel_tcd/derived/ndvi/<NDVI_FILE>.tif")
NDOM_PATH = Path("data/multichannel_tcd/raw/ndom/<NDOM_FILE>.tif")

MODEL_PATH = Path("models/<CHECKPOINT>.pth")

OUT_DIR = Path("outputs/<OUTPUT_DIRECTORY>")
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_PRED = OUT_DIR / "prediction_<TILE_ID>.png"
OUT_OVERLAY = OUT_DIR / "overlay_<TILE_ID>.png"
```

Run:

```powershell
python src/predict_full_tile_multichannel.py
```

The script produces:

```text
prediction_<TILE_ID>.png
overlay_<TILE_ID>.png
```

The prediction image contains the binary tree mask. The overlay image visualizes predicted tree pixels in green on top of the RGB orthophoto.

---

## 9. M5 Full-Tile Prediction

For M5, use:

```python
MODEL_PATH = Path("models/m5_unet_best.pth")
```

The model definition must be:

```python
model = smp.Unet(
    encoder_name="efficientnet-b3",
    encoder_weights=None,
    in_channels=5,
    classes=1,
    activation=None,
)
```

Set a suitable output directory, for example:

```python
OUT_DIR = Path(
    "outputs/multichannel_rgb_ndvi_ndom/full_tile_example_m5"
)
```

Then run:

```powershell
python src/predict_full_tile_multichannel.py
```

---

## 10. S2 Full-Tile Prediction

For S2, change the checkpoint path to:

```python
MODEL_PATH = Path("models/s2_segformer_best.pth")
```

Replace the M5 model definition:

```python
model = smp.Unet(
    encoder_name="efficientnet-b3",
    encoder_weights=None,
    in_channels=5,
    classes=1,
    activation=None,
)
```

with:

```python
model = smp.Segformer(
    encoder_name="mit_b3",
    encoder_weights=None,
    in_channels=5,
    classes=1,
    activation=None,
)
```

Use a separate output directory, for example:

```python
OUT_DIR = Path(
    "outputs/multichannel_rgb_ndvi_ndom/full_tile_example_s2"
)
```

Then run:

```powershell
python src/predict_full_tile_multichannel.py
```

No further change to the inference logic is required.

---

# Training

## 11. Train M5

The M5 training script is:

```text
src/train_unet_multichannel.py
```

It uses:

- U-Net
- EfficientNet-B3 encoder
- ImageNet initialization
- five input channels
- BCEWithLogits loss plus Dice loss
- AdamW
- learning rate `1e-4`
- batch size `2`
- 50 epochs
- horizontal and vertical flip augmentation for training only

The configured dataset paths are:

```python
TRAIN_BASE = Path("data/multichannel_tcd/patches_5728_5770/train")
VAL_BASE = Path("data/multichannel_tcd/patches_5728_5770/val")
```

Run:

```powershell
python src/train_unet_multichannel.py
```

The script writes:

```text
m5_unet_efficientnet_b3_5728_5770_imagenet_clean_best.pth
m5_unet_efficientnet_b3_5728_5770_imagenet_clean_last.pth
```

The best checkpoint is selected according to the lowest validation loss.

An internet connection may be required during the first training run because the U-Net and SegFormer encoders are initialized with ImageNet weights. Evaluation and inference with the provided checkpoints do not require downloading ImageNet weights.

---

## 12. Train S2

The S2 training script is:

```text
src/train_segformer_multichannel.py
```

It uses:

- SegFormer
- MiT-B3 encoder
- ImageNet initialization
- five input channels
- BCEWithLogits loss plus Dice loss
- AdamW
- learning rate `1e-4`
- batch size `2`
- 50 epochs
- automatic mixed precision when CUDA is available
- horizontal and vertical flip augmentation for training only

The configured dataset paths are:

```python
TRAIN_BASE = Path("data/multichannel_tcd/patches_5728_5770/train")
VAL_BASE = Path("data/multichannel_tcd/patches_5728_5770/val")
```

Run:

```powershell
python src/train_segformer_multichannel.py
```

The script writes:

```text
s2_segformer_mit_b3_5728_5770_best.pth
s2_segformer_mit_b3_5728_5770_last.pth
```

The best checkpoint is selected according to the lowest validation loss.

---

# Optional Data Preparation

The prepared patch dataset used for the reported results is already included. Therefore, the following preprocessing steps are not required for directly testing the checkpoints or reproducing the submitted evaluation.

They are included to document the data-preparation workflow.

---

## 13. NDVI Preparation

The NDVI rasters used in the final experiments were created in QGIS from the red and near-infrared bands of the NRW RGBI orthophotos.

The standard NDVI calculation was used:

```text
NDVI = (NIR - Red) / (NIR + Red)
```

The resulting GeoTIFF rasters are included in:

```text
data/multichannel_tcd/derived/ndvi/
```

No separate Python NDVI-generation script is required for reproducing the submitted experiments.

For new source tiles, NDVI must be created and exported on the same spatial grid as the corresponding DOP raster.

---

## 14. Binary Mask Generation

The tree polygons were manually annotated in QGIS and rasterized to GeoTIFF masks.

The original vector annotations are located in:

```text
data/multichannel_tcd/annotations/polygons/
```

The raster masks are located in:

```text
data/multichannel_tcd/annotations/masks/
```

To convert a rasterized mask into a binary `uint8` GeoTIFF, configure these paths in:

```text
src/binarize_mask.py
```

```python
IN_MASK = Path(
    "data/multichannel_tcd/annotations/masks/<INPUT_MASK>.tif"
)

OUT_MASK = Path(
    "data/multichannel_tcd/annotations/masks/<OUTPUT_BINARY_MASK>.tif"
)
```

Run:

```powershell
python src/binarize_mask.py
```

All values greater than zero are converted to tree class `1`. All remaining pixels are converted to non-tree class `0`.

The georeferencing metadata are preserved.

---

## 15. Training Patch Generation

The script:

```text
src/create_training_patches_multichannel.py
```

creates aligned RGB, NDVI, nDOM, and mask patches.

The final configuration uses:

```python
PATCH_SIZE = 256
STRIDE = 128

MIN_TREE_RATIO = 0.002
NEGATIVE_KEEP_PROBABILITY = 0.08
VAL_RATIO = 0.2

random.seed(42)
```

Before running the script, configure:

```python
RGB_PATH = Path("<DOP_PATH>")
NDVI_PATH = Path("<NDVI_PATH>")
NDOM_PATH = Path("<NDOM_PATH>")
MASK_PATH = Path("<BINARY_MASK_PATH>")

OUT_BASE = Path("<OUTPUT_PATCH_DIRECTORY>")
```

Also update the output filename stem:

```python
stem = f"<TILE_ID>_x{x}_y{y}"
```

The script creates:

```text
<OUTPUT_PATCH_DIRECTORY>/
├── train/
│   ├── rgb/
│   ├── ndvi/
│   ├── ndom/
│   └── masks/
└── val/
    ├── rgb/
    ├── ndvi/
    ├── ndom/
    └── masks/
```

RGB, NDVI, nDOM, and mask files belonging to one sample use the same filename stem.

The nDOM raster is resampled to the DOP patch grid using bilinear interpolation. Values below zero are set to zero, and heights between 0 and 30 metres are normalized to `uint8`.

Patches with a tree-pixel ratio below `0.002` are usually removed. Eight percent of these mostly negative patches are retained to preserve negative examples.

The validation split is created randomly using:

```python
VAL_RATIO = 0.2
random.seed(42)
```

The exact prepared dataset used for the reported results is already included in:

```text
data/multichannel_tcd/patches_5728_5770/
```

---

# Final Models and Reported Results

## 16. Final Model Checkpoints

The submitted final checkpoints are:

```text
models/m5_unet_best.pth
models/s2_segformer_best.pth
```

M5 corresponds to:

```text
U-Net with EfficientNet-B3 encoder
```

S2 corresponds to:

```text
SegFormer with MiT-B3 encoder
```

---

## 17. Reported Global Metrics

| Metric | S2 SegFormer MiT-B3 | M5 U-Net EfficientNet-B3 |
|---|---:|---:|
| Dice/F1 | 0.9343 | 0.9222 |
| IoU | 0.8767 | 0.8557 |
| Precision | 0.9201 | 0.9290 |
| Recall | 0.9489 | 0.9155 |
| MCC | 0.9230 | 0.9091 |
| Pixel Accuracy | 0.9805 | 0.9775 |

M5 achieved the highest precision and produced more conservative predictions.

S2 achieved the strongest overall segmentation performance and the highest recall, indicating more complete tree-cover detection.

---

## 18. Reproducibility Notes

- The submitted `patches_5728_5770` directory contains the exact prepared training and validation data used for the final experiments.

- The preprocessing scripts document the underlying workflow, but rebuilding the combined `patches_5728_5770` dataset from the raw rasters requires running the patch-generation workflow separately for each annotated tile and combining the resulting directories.

- The submitted M4 and S1 prediction masks are included so that `evaluate_head_to_head.py` can be executed without regenerating these earlier model predictions.

- Retraining uses fixed random seeds, but bitwise-identical checkpoints and metrics are not guaranteed across different GPUs, operating systems, CUDA versions, or CuDNN implementations. Retrained results should be comparable, but may differ slightly from the submitted checkpoints.

- The random seed used for patch selection and model training was `42`
- Training augmentation was applied only to the training split
- Validation data were not augmented
- The prediction threshold was `0.5`
- The prepared dataset should be used when exact reproduction of the reported evaluation is desired
- NDVI rasters used in the experiments were generated in QGIS and are included in the submission
- Regenerating patches may produce differences if source paths, source rasters, masks, filename stems, or random operations are changed.