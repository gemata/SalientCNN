import argparse
import json
import os

import matplotlib.pyplot as plt
import torch
from tqdm import tqdm

from data_loader import SaliencyDataset, collect_pairs, dataset_diagnostics
from sod_model import SODNet
from utils import compute_binary_metrics, ensure_dir, mae, safe_train_test_split


def save_preview(images, masks, preds, out_path: str, max_items: int = 4):
    num = min(max_items, images.size(0))
    fig, axes = plt.subplots(num, 4, figsize=(12, 3 * num))
    if num == 1:
        axes = [axes]

    for i in range(num):
        img = images[i].permute(1, 2, 0).cpu().numpy()
        gt = masks[i, 0].cpu().numpy()
        pr = preds[i, 0].cpu().numpy()

        axes[i][0].imshow(img)
        axes[i][0].set_title("Input")
        axes[i][0].axis("off")

        axes[i][1].imshow(gt, cmap="gray")
        axes[i][1].set_title("Ground Truth")
        axes[i][1].axis("off")

        axes[i][2].imshow(pr, cmap="gray")
        axes[i][2].set_title("Prediction")
        axes[i][2].axis("off")

        overlay = img.copy()
        overlay[:, :, 0] = (0.7 * overlay[:, :, 0] + 0.3 * pr).clip(0, 1)
        axes[i][3].imshow(overlay)
        axes[i][3].set_title("Overlay")
        axes[i][3].axis("off")

    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Evaluate SOD model on test set.")
    parser.add_argument("--data_root", type=str, default="raw_data", help="Root containing DUTS-TR and DUTS-TE")
    parser.add_argument("--tr_subdir", type=str, default="DUTS-TR")
    parser.add_argument("--te_subdir", type=str, default="DUTS-TE")
    parser.add_argument("--images_subdir", type=str, default="images")
    parser.add_argument("--masks_subdir", type=str, default="masks")
    parser.add_argument("--image_size", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best.pt")
    parser.add_argument("--split_file", type=str, default="checkpoints/data_split.json")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default="outputs")
    args = parser.parse_args()

    ensure_dir(args.output_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tr_images_dir = os.path.join(args.data_root, args.tr_subdir, args.images_subdir)
    tr_masks_dir = os.path.join(args.data_root, args.tr_subdir, args.masks_subdir)
    te_images_dir = os.path.join(args.data_root, args.te_subdir, args.images_subdir)
    te_masks_dir = os.path.join(args.data_root, args.te_subdir, args.masks_subdir)

    if not all(
        os.path.isdir(d)
        for d in (tr_images_dir, tr_masks_dir, te_images_dir, te_masks_dir)
    ):
        raise FileNotFoundError(
            "Could not find required dataset folders under data_root."
        )

    test_pairs = []
    if os.path.isfile(args.split_file):
        with open(args.split_file, "r", encoding="utf-8") as f:
            payload = json.load(f)
        test_pairs = [tuple(p) for p in payload.get("test_pairs", [])]
        print(f"[Split] Loaded test split from {args.split_file} ({len(test_pairs)} samples)")
    else:
        tr_pairs = collect_pairs(tr_images_dir, tr_masks_dir)
        te_pairs = collect_pairs(te_images_dir, te_masks_dir)
        all_pairs = tr_pairs + te_pairs
        diag_tr = dataset_diagnostics(tr_images_dir, tr_masks_dir)
        diag_te = dataset_diagnostics(te_images_dir, te_masks_dir)
        if len(all_pairs) < 10:
            raise ValueError(
                f"Not enough paired samples found. DUTS-TR pairs: {diag_tr['paired_count']}, "
                f"DUTS-TE pairs: {diag_te['paired_count']}."
            )
        # Fallback only when split file is missing.
        _, remain_pairs = safe_train_test_split(all_pairs, test_size=0.30, seed=args.seed)
        _, test_pairs = safe_train_test_split(remain_pairs, test_size=0.50, seed=args.seed)
        print("[Split] split_file not found; generated fallback 70/15/15 test split.")
    test_ds = SaliencyDataset(test_pairs, image_size=args.image_size, augment=False)
    test_loader = torch.utils.data.DataLoader(
        test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers
    )

    model = SODNet().to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    metrics_sum = {"iou": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0, "mae": 0.0}
    batches = 0
    first_batch_saved = False

    with torch.no_grad():
        for images, masks in tqdm(test_loader, desc="Evaluating"):
            images = images.to(device)
            masks = masks.to(device)
            preds = model(images)

            m = compute_binary_metrics(preds, masks)
            metrics_sum["iou"] += m["iou"]
            metrics_sum["precision"] += m["precision"]
            metrics_sum["recall"] += m["recall"]
            metrics_sum["f1"] += m["f1"]
            metrics_sum["mae"] += mae(preds, masks)
            batches += 1

            if not first_batch_saved:
                save_preview(images.cpu(), masks.cpu(), preds.cpu(), os.path.join(args.output_dir, "sample_predictions.png"))
                first_batch_saved = True

    results = {k: v / max(1, batches) for k, v in metrics_sum.items()}
    print("Test metrics:")
    for k, v in results.items():
        print(f"- {k}: {v:.4f}")

    with open(os.path.join(args.output_dir, "metrics.txt"), "w", encoding="utf-8") as f:
        for k, v in results.items():
            f.write(f"{k}: {v:.6f}\n")


if __name__ == "__main__":
    main()
