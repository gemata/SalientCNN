import argparse
import json
import os
from typing import Dict, Tuple

import torch
import torch.nn as nn
from tqdm import tqdm

from data_loader import collect_pairs, dataset_diagnostics, make_loaders
from sod_model import SODNet
from utils import (
    compute_binary_metrics,
    ensure_dir,
    load_checkpoint,
    safe_train_test_split,
    save_checkpoint,
    set_seed,
)


def iou_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    intersection = (pred * target).sum(dim=(1, 2, 3))
    union = (pred + target - pred * target).sum(dim=(1, 2, 3))
    iou = (intersection + eps) / (union + eps)
    return 1.0 - iou.mean()


def criterion(pred: torch.Tensor, target: torch.Tensor, bce_fn: nn.Module) -> torch.Tensor:
    bce = bce_fn(pred, target)
    iou = iou_loss(pred, target)
    return bce + 0.5 * iou


def run_epoch(
    model: nn.Module,
    loader,
    optimizer,
    device: torch.device,
    bce_fn: nn.Module,
    train: bool = True,
) -> Tuple[float, Dict[str, float]]:
    model.train(train)

    total_loss = 0.0
    total_iou = 0.0
    total_precision = 0.0
    total_recall = 0.0
    total_f1 = 0.0
    total_batches = 0

    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        progress = tqdm(loader, desc="Train" if train else "Val", leave=False)
        for images, masks in progress:
            images = images.to(device)
            masks = masks.to(device)

            preds = model(images)
            loss = criterion(preds, masks, bce_fn)

            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            metrics = compute_binary_metrics(preds.detach(), masks.detach())
            total_loss += loss.item()
            total_iou += metrics["iou"]
            total_precision += metrics["precision"]
            total_recall += metrics["recall"]
            total_f1 += metrics["f1"]
            total_batches += 1

            progress.set_postfix(loss=f"{loss.item():.4f}", iou=f"{metrics['iou']:.4f}")

    avg_loss = total_loss / max(total_batches, 1)
    avg_metrics = {
        "iou": total_iou / max(total_batches, 1),
        "precision": total_precision / max(total_batches, 1),
        "recall": total_recall / max(total_batches, 1),
        "f1": total_f1 / max(total_batches, 1),
    }
    return avg_loss, avg_metrics


def main():
    parser = argparse.ArgumentParser(description="Train a Salient Object Detection model.")
    parser.add_argument("--data_root", type=str, default="raw_data", help="Root containing DUTS-TR and DUTS-TE")
    parser.add_argument("--tr_subdir", type=str, default="DUTS-TR")
    parser.add_argument("--te_subdir", type=str, default="DUTS-TE")
    parser.add_argument("--images_subdir", type=str, default="images")
    parser.add_argument("--masks_subdir", type=str, default="masks")
    parser.add_argument("--image_size", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--patience", type=int, default=15, help="Early stopping patience")
    args = parser.parse_args()

    set_seed(args.seed)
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
            "Could not find required dataset folders.\n"
            f"Expected: {tr_images_dir}\n"
            f"Expected: {tr_masks_dir}\n"
            f"Expected: {te_images_dir}\n"
            f"Expected: {te_masks_dir}\n"
            "Tip: keep the structure raw_data/DUTS-TR/images,masks and raw_data/DUTS-TE/images,masks."
        )

    tr_pairs = collect_pairs(tr_images_dir, tr_masks_dir)
    te_pairs = collect_pairs(te_images_dir, te_masks_dir)
    pairs = tr_pairs + te_pairs
    if len(pairs) < 10:
        tr_diag = dataset_diagnostics(tr_images_dir, tr_masks_dir)
        te_diag = dataset_diagnostics(te_images_dir, te_masks_dir)
        raise ValueError(
            f"Not enough paired samples found across DUTS-TR + DUTS-TE (need >=10, found {len(pairs)}).\n"
            f"DUTS-TR pairs: {tr_diag['paired_count']} | DUTS-TE pairs: {te_diag['paired_count']}\n"
            "Ensure images and masks have matching base filenames."
        )

    # Requirement split: Train 70%, Validation 15%, Test 15%.
    train_pairs, remain_pairs = safe_train_test_split(pairs, test_size=0.30, seed=args.seed)
    val_pairs, test_pairs = safe_train_test_split(remain_pairs, test_size=0.50, seed=args.seed)

    train_loader, val_loader, _ = make_loaders(
        train_pairs,
        val_pairs,
        test_pairs,
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    model = SODNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    bce_fn = nn.BCELoss()

    ensure_dir(args.checkpoint_dir)
    last_ckpt = os.path.join(args.checkpoint_dir, "last.pt")
    best_ckpt = os.path.join(args.checkpoint_dir, "best.pt")
    log_path = os.path.join(args.checkpoint_dir, "train_log.csv")
    split_path = os.path.join(args.checkpoint_dir, "data_split.json")

    split_payload = {
        "train_pairs": train_pairs,
        "val_pairs": val_pairs,
        "test_pairs": test_pairs,
    }
    with open(split_path, "w", encoding="utf-8") as f:
        json.dump(split_payload, f, indent=2)
    print(f"[Split] Saved train/val/test split to {split_path}")

    start_epoch = 0
    best_val_loss = float("inf")
    epochs_without_improve = 0

    if args.resume and os.path.exists(last_ckpt):
        start_epoch, best_val_loss = load_checkpoint(last_ckpt, model, optimizer, device)
        start_epoch += 1
        print(f"[Resume] Loaded checkpoint from epoch {start_epoch - 1}.")
    elif args.resume:
        print("[Resume] No checkpoint found. Starting from scratch.")

    if start_epoch == 0:
        with open(log_path, "w", encoding="utf-8") as f:
            f.write(
                "epoch,train_loss,val_loss,train_iou,val_iou,train_precision,val_precision,"
                "train_recall,val_recall,train_f1,val_f1\n"
            )

    for epoch in range(start_epoch, args.epochs):
        print(f"\nEpoch {epoch + 1}/{args.epochs}")
        train_loss, train_metrics = run_epoch(model, train_loader, optimizer, device, bce_fn, train=True)
        val_loss, val_metrics = run_epoch(model, val_loader, optimizer, device, bce_fn, train=False)

        print(
            f"Train loss={train_loss:.4f}, IoU={train_metrics['iou']:.4f}, "
            f"P={train_metrics['precision']:.4f}, R={train_metrics['recall']:.4f}, F1={train_metrics['f1']:.4f} | "
            f"Val loss={val_loss:.4f}, IoU={val_metrics['iou']:.4f}, "
            f"P={val_metrics['precision']:.4f}, R={val_metrics['recall']:.4f}, F1={val_metrics['f1']:.4f}"
        )

        with open(log_path, "a", encoding="utf-8") as f:
            f.write(
                f"{epoch},{train_loss:.6f},{val_loss:.6f},"
                f"{train_metrics['iou']:.6f},{val_metrics['iou']:.6f},"
                f"{train_metrics['precision']:.6f},{val_metrics['precision']:.6f},"
                f"{train_metrics['recall']:.6f},{val_metrics['recall']:.6f},"
                f"{train_metrics['f1']:.6f},{val_metrics['f1']:.6f}\n"
            )

        save_checkpoint(last_ckpt, model, optimizer, epoch, best_val_loss)
        print(f"[Checkpoint] Saved latest checkpoint to {last_ckpt}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_without_improve = 0
            save_checkpoint(best_ckpt, model, optimizer, epoch, best_val_loss)
            print(f"[Checkpoint] New best model saved to {best_ckpt}")
        else:
            epochs_without_improve += 1
            if epochs_without_improve >= args.patience:
                print("Early stopping triggered.")
                break

    print("Training complete.")


if __name__ == "__main__":
    main()
