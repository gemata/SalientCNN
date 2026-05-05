import os
import random
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def compute_binary_metrics(pred: torch.Tensor, target: torch.Tensor, threshold: float = 0.5) -> Dict[str, float]:
    pred_bin = (pred >= threshold).float()
    target_bin = (target >= 0.5).float()

    tp = (pred_bin * target_bin).sum().item()
    fp = (pred_bin * (1 - target_bin)).sum().item()
    fn = ((1 - pred_bin) * target_bin).sum().item()
    tn = ((1 - pred_bin) * (1 - target_bin)).sum().item()

    eps = 1e-8
    iou = tp / (tp + fp + fn + eps)
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = 2 * precision * recall / (precision + recall + eps)

    return {
        "iou": iou,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def mae(pred: torch.Tensor, target: torch.Tensor) -> float:
    return torch.abs(pred - target).mean().item()


def save_checkpoint(
    path: str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    best_val_loss: float,
) -> None:
    payload = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch,
        "best_val_loss": best_val_loss,
    }
    torch.save(payload, path)


def load_checkpoint(path: str, model: torch.nn.Module, optimizer: torch.optim.Optimizer, device: torch.device):
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    epoch = int(ckpt.get("epoch", 0))
    best_val_loss = float(ckpt.get("best_val_loss", 1e9))
    return epoch, best_val_loss


def split_pairs(
    pairs: Sequence[Tuple[str, str]],
    seed: int = 42,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]], List[Tuple[str, str]]]:
    total = len(pairs)
    if total == 0:
        return [], [], []
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-8:
        raise ValueError("Split ratios must sum to 1.0")

    pairs_copy = list(pairs)
    rng = random.Random(seed)
    rng.shuffle(pairs_copy)

    train_end = int(total * train_ratio)
    val_end = train_end + int(total * val_ratio)

    # Keep all samples even after integer rounding.
    train_pairs = pairs_copy[:train_end]
    val_pairs = pairs_copy[train_end:val_end]
    test_pairs = pairs_copy[val_end:]
    return train_pairs, val_pairs, test_pairs


def safe_train_test_split(pairs: Sequence[Tuple[str, str]], test_size: float, seed: int):
    try:
        from sklearn.model_selection import train_test_split  # type: ignore

        return train_test_split(pairs, test_size=test_size, random_state=seed)
    except Exception:
        # Fallback to deterministic split if sklearn stack is broken.
        pairs_copy = list(pairs)
        rng = random.Random(seed)
        rng.shuffle(pairs_copy)
        split_idx = int(len(pairs_copy) * (1.0 - test_size))
        return pairs_copy[:split_idx], pairs_copy[split_idx:]
