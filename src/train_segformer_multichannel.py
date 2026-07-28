from pathlib import Path
import random

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import segmentation_models_pytorch as smp

# Config-box
# ---
TRAIN_BASE = Path("data/multichannel_tcd/patches_5728_5770/train")
VAL_BASE = Path("data/multichannel_tcd/patches_5728_5770/val")

BATCH_SIZE = 2
EPOCHS = 50
LR = 1e-4
SEED = 42

BEST_MODEL_PATH = Path("models/s2_segformer_best.pth")
LAST_MODEL_PATH = Path("models/s2_segformer_last.pth")
BEST_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

USE_AMP = True
# ---

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision("high")


class MultichannelTreeDataset(Dataset):
    def __init__(self, base_dir, augment=False):
        self.rgb_dir = base_dir / "rgb"
        self.ndvi_dir = base_dir / "ndvi"
        self.ndom_dir = base_dir / "ndom"
        self.mask_dir = base_dir / "masks"
        self.augment = augment

        self.images = sorted(self.rgb_dir.glob("*.png"))

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        rgb_path = self.images[idx]
        stem = rgb_path.stem

        ndvi_path = self.ndvi_dir / f"{stem}.png"
        ndom_path = self.ndom_dir / f"{stem}.png"
        mask_path = self.mask_dir / f"{stem}.png"

        rgb = cv2.imread(str(rgb_path))
        if rgb is None:
            raise ValueError(f"Could not read RGB: {rgb_path}")
        rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)

        ndvi = cv2.imread(str(ndvi_path), cv2.IMREAD_GRAYSCALE)
        ndom = cv2.imread(str(ndom_path), cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

        if ndvi is None:
            raise ValueError(f"Could not read NDVI: {ndvi_path}")
        if ndom is None:
            raise ValueError(f"Could not read nDOM: {ndom_path}")
        if mask is None:
            raise ValueError(f"Could not read mask: {mask_path}")

        if self.augment and random.random() < 0.5:
            rgb = np.fliplr(rgb).copy()
            ndvi = np.fliplr(ndvi).copy()
            ndom = np.fliplr(ndom).copy()
            mask = np.fliplr(mask).copy()

        if self.augment and random.random() < 0.5:
            rgb = np.flipud(rgb).copy()
            ndvi = np.flipud(ndvi).copy()
            ndom = np.flipud(ndom).copy()
            mask = np.flipud(mask).copy()

        rgb = rgb.astype(np.float32) / 255.0
        ndvi = ndvi.astype(np.float32) / 255.0
        ndom = ndom.astype(np.float32) / 255.0

        mask = (mask > 0).astype(np.float32)

        # RGB + NDVI + nDOM = 5 Kanäle
        image = np.dstack([rgb, ndvi, ndom])
        image = np.transpose(image, (2, 0, 1))

        image = torch.tensor(image, dtype=torch.float32)
        mask = torch.tensor(mask, dtype=torch.float32).unsqueeze(0)

        return image, mask


def dice_loss(preds, targets, smooth=1.0):
    preds = torch.sigmoid(preds)

    preds = preds.view(-1)
    targets = targets.view(-1)

    intersection = (preds * targets).sum()

    dice = (2.0 * intersection + smooth) / (
        preds.sum() + targets.sum() + smooth
    )

    return 1.0 - dice


def combined_loss(preds, targets, bce_loss):
    # Falls SegFormer-Ausgabe nicht exakt Patchgröße hat
    if preds.shape[-2:] != targets.shape[-2:]:
        preds = F.interpolate(
            preds,
            size=targets.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

    return bce_loss(preds, targets) + dice_loss(preds, targets)


train_dataset = MultichannelTreeDataset(TRAIN_BASE, augment=True)
val_dataset = MultichannelTreeDataset(VAL_BASE, augment=False)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    pin_memory=True,
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    pin_memory=True,
)

print(f"Train samples: {len(train_dataset)}")
print(f"Val samples:   {len(val_dataset)}")


model = smp.Segformer(
    encoder_name="mit_b3",
    encoder_weights="imagenet",
    in_channels=5,
    classes=1,
    activation=None,
)

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

model = model.to(device)


bce_loss = torch.nn.BCEWithLogitsLoss()
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LR,
    weight_decay=1e-4,
)

best_val_loss = float("inf")


scaler = torch.cuda.amp.GradScaler(enabled=(device == "cuda" and USE_AMP))
for epoch in range(EPOCHS):
    model.train()
    train_loss = 0.0

    for batch_idx, (images, masks) in enumerate(train_loader):
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        optimizer.zero_grad()

        with torch.cuda.amp.autocast(enabled=(device == "cuda" and USE_AMP)):
            preds = model(images)
            loss = combined_loss(preds, masks, bce_loss)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        train_loss += loss.item()
        if (batch_idx + 1) % 200 == 0:
            print(
                f"Epoch {epoch + 1}/{EPOCHS} | "
                f"batch {batch_idx + 1}/{len(train_loader)} | "
                f"loss={loss.item():.4f}"
            )

    avg_train_loss = train_loss / len(train_loader)

    model.eval()
    val_loss = 0.0

    with torch.no_grad():
        for images, masks in val_loader:
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            with torch.cuda.amp.autocast(enabled=(device == "cuda" and USE_AMP)):
                preds = model(images)
                loss = combined_loss(preds, masks, bce_loss)

            val_loss += loss.item()

    avg_val_loss = val_loss / len(val_loader)

    print(
        f"Epoch {epoch + 1}/{EPOCHS} | "
        f"train_loss={avg_train_loss:.4f} | "
        f"val_loss={avg_val_loss:.4f}"
    )

    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        torch.save(model.state_dict(), BEST_MODEL_PATH)
        print(f"Saved new best model: {BEST_MODEL_PATH}")


torch.save(model.state_dict(), LAST_MODEL_PATH)

print(f"Saved last model: {LAST_MODEL_PATH}")
print(f"Best val_loss: {best_val_loss:.4f}")
print("Training finished.")