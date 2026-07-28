from pathlib import Path
import csv

import cv2
import numpy as np

# Config-box
# ---
GT_DIR = Path("data/multichannel_tcd/patches_5728_5770/val/masks")

MODELS = [
    {
        "name": "M4_UNet_ResNet34_ImageNet_clean",
        "pred_dir": Path("outputs/head_to_head/m4_unet_resnet34_imagenet_clean/val_predictions"),
    },
    {
        "name": "S1_SegFormer_MiT_B0_ImageNet_clean",
        "pred_dir": Path("outputs/head_to_head/s1_segformer_mit_b0_imagenet_clean/val_predictions"),
    },
    {
        "name": "S2_SegFormer_MiT_B3_ImageNet_clean",
        "pred_dir": Path("outputs/head_to_head/s2_segformer_mit_b3_imagenet_clean/val_predictions"),
    },
    {
        "name": "M5_UNet_EfficientNet_B3_ImageNet_clean",
        "pred_dir": Path("outputs/head_to_head/m5_unet_efficientnet_b3_imagenet_clean/val_predictions"),
    },
]

OUT_CSV = Path("outputs/head_to_head/evaluation_head_to_head.csv")
OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
# ---

def calculate_metrics(pred, gt):
    pred = pred > 0
    gt = gt > 0

    tp = np.logical_and(pred, gt).sum()
    fp = np.logical_and(pred, ~gt).sum()
    fn = np.logical_and(~pred, gt).sum()
    tn = np.logical_and(~pred, ~gt).sum()

    dice = (2 * tp) / (2 * tp + fp + fn + 1e-8)
    iou = tp / (tp + fp + fn + 1e-8)
    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    pixel_accuracy = (tp + tn) / (tp + tn + fp + fn + 1e-8)

    return dice, iou, precision, recall, pixel_accuracy, tp, fp, fn, tn


def calculate_mcc(tp, fp, fn, tn):
    tp = float(tp)
    fp = float(fp)
    fn = float(fn)
    tn = float(tn)

    numerator = (tp * tn) - (fp * fn)

    denominator = np.sqrt(
        (tp + fp) *
        (tp + fn) *
        (tn + fp) *
        (tn + fn)
    )

    if denominator == 0:
        return 0.0

    return numerator / denominator

results = []

for model_cfg in MODELS:
    model_name = model_cfg["name"]
    pred_dir = model_cfg["pred_dir"]

    scores = []

    total_tp = 0
    total_fp = 0
    total_fn = 0
    total_tn = 0

    missing = 0

    for gt_path in sorted(GT_DIR.glob("*.png")):
        pred_path = pred_dir / f"{gt_path.stem}_prediction.png"

        if not pred_path.exists():
            missing += 1
            continue

        gt = cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE)
        pred = cv2.imread(str(pred_path), cv2.IMREAD_GRAYSCALE)

        if gt is None:
            print(f"Could not read GT: {gt_path}")
            continue

        if pred is None:
            print(f"Could not read prediction: {pred_path}")
            continue

        dice, iou, precision, recall, pixel_accuracy, tp, fp, fn, tn = calculate_metrics(
            pred, gt
        )

        scores.append([dice, iou, precision, recall, pixel_accuracy])

        total_tp += tp
        total_fp += fp
        total_fn += fn
        total_tn += tn

    if len(scores) == 0:
        raise RuntimeError(f"No matching predictions for {model_name}")

    scores = np.array(scores)

    global_dice = (2 * total_tp) / (2 * total_tp + total_fp + total_fn + 1e-8)
    global_iou = total_tp / (total_tp + total_fp + total_fn + 1e-8)
    global_precision = total_tp / (total_tp + total_fp + 1e-8)
    global_recall = total_tp / (total_tp + total_fn + 1e-8)
    global_pixel_accuracy = (total_tp + total_tn) / (
        total_tp + total_tn + total_fp + total_fn + 1e-8
    )
    global_mcc = calculate_mcc(total_tp, total_fp, total_fn, total_tn)

    result = {
        "model": model_name,
        "num_samples": len(scores),
        "missing_predictions": missing,

        "mean_dice_f1": scores[:, 0].mean(),
        "mean_iou": scores[:, 1].mean(),
        "mean_precision": scores[:, 2].mean(),
        "mean_recall": scores[:, 3].mean(),
        "global_mcc": global_mcc,
        "mean_pixel_accuracy": scores[:, 4].mean(),

        "global_dice_f1": global_dice,
        "global_iou": global_iou,
        "global_precision": global_precision,
        "global_recall": global_recall,
        "global_pixel_accuracy": global_pixel_accuracy,

        "tp": int(total_tp),
        "fp": int(total_fp),
        "fn": int(total_fn),
        "tn": int(total_tn),
    }

    results.append(result)

    print("\n" + "=" * 60)
    print(model_name)
    print("=" * 60)
    print(f"Matched patches:       {result['num_samples']}")
    print(f"Missing predictions:   {result['missing_predictions']}")

    print("\nPatch-wise mean metrics")
    print(f"mean_dice_f1:          {result['mean_dice_f1']:.4f}")
    print(f"mean_iou:              {result['mean_iou']:.4f}")
    print(f"mean_precision:        {result['mean_precision']:.4f}")
    print(f"mean_recall:           {result['mean_recall']:.4f}")
    print(f"mean_pixel_accuracy:   {result['mean_pixel_accuracy']:.4f}")

    print("\nGlobal metrics from aggregated confusion matrix")
    print(f"global_dice_f1:        {result['global_dice_f1']:.4f}")
    print(f"global_iou:            {result['global_iou']:.4f}")
    print(f"global_precision:      {result['global_precision']:.4f}")
    print(f"global_recall:         {result['global_recall']:.4f}")
    print(f"global_mcc:            {result['global_mcc']:.4f}")
    print(f"global_pixel_accuracy: {result['global_pixel_accuracy']:.4f}")

    print("\nConfusion Matrix")
    print(f"TP: {result['tp']}")
    print(f"FP: {result['fp']}")
    print(f"FN: {result['fn']}")
    print(f"TN: {result['tn']}")


with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

print(f"\nSaved CSV: {OUT_CSV}")