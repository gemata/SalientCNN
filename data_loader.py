import os
import random
from typing import List, Sequence, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


def _is_image_file(path: str) -> bool:
    valid_ext = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
    return path.lower().endswith(valid_ext)


def collect_pairs(images_dir: str, masks_dir: str) -> List[Tuple[str, str]]:
    image_map = {}
    mask_map = {}

    for root, _, files in os.walk(images_dir):
        for name in files:
            full_path = os.path.join(root, name)
            if _is_image_file(full_path):
                stem = os.path.splitext(name)[0]
                image_map[stem] = full_path

    for root, _, files in os.walk(masks_dir):
        for name in files:
            full_path = os.path.join(root, name)
            if _is_image_file(full_path):
                stem = os.path.splitext(name)[0]
                mask_map[stem] = full_path

    common = sorted(set(image_map.keys()).intersection(mask_map.keys()))
    pairs = [(image_map[s], mask_map[s]) for s in common]
    return pairs


def dataset_diagnostics(images_dir: str, masks_dir: str) -> dict:
    image_stems = set()
    mask_stems = set()

    for root, _, files in os.walk(images_dir):
        for name in files:
            full_path = os.path.join(root, name)
            if _is_image_file(full_path):
                image_stems.add(os.path.splitext(name)[0])

    for root, _, files in os.walk(masks_dir):
        for name in files:
            full_path = os.path.join(root, name)
            if _is_image_file(full_path):
                mask_stems.add(os.path.splitext(name)[0])

    common = image_stems.intersection(mask_stems)
    only_images = sorted(image_stems - mask_stems)
    only_masks = sorted(mask_stems - image_stems)

    return {
        "image_count": len(image_stems),
        "mask_count": len(mask_stems),
        "paired_count": len(common),
        "only_images_preview": only_images[:5],
        "only_masks_preview": only_masks[:5],
    }


class SaliencyDataset(Dataset):
    def __init__(
        self,
        pairs: Sequence[Tuple[str, str]],
        image_size: int = 128,
        augment: bool = False,
    ):
        self.pairs = list(pairs)
        self.image_size = image_size
        self.augment = augment

    def __len__(self) -> int:
        return len(self.pairs)

    def _augment(self, image: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if random.random() < 0.5:
            image = cv2.flip(image, 1)
            mask = cv2.flip(mask, 1)

        if random.random() < 0.5:
            factor = 0.8 + random.random() * 0.4
            image = np.clip(image * factor, 0, 255).astype(np.uint8)

        if random.random() < 0.5:
            h, w = image.shape[:2]
            crop_ratio = random.uniform(0.8, 1.0)
            ch, cw = int(h * crop_ratio), int(w * crop_ratio)
            y1 = random.randint(0, h - ch)
            x1 = random.randint(0, w - cw)
            image = image[y1 : y1 + ch, x1 : x1 + cw]
            mask = mask[y1 : y1 + ch, x1 : x1 + cw]

        return image, mask

    def __getitem__(self, idx: int):
        image_path, mask_path = self.pairs[idx]

        image = cv2.imread(image_path, cv2.IMREAD_COLOR)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        if image is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")
        if mask is None:
            raise FileNotFoundError(f"Could not read mask: {mask_path}")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if self.augment:
            image, mask = self._augment(image, mask)

        image = cv2.resize(image, (self.image_size, self.image_size), interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask, (self.image_size, self.image_size), interpolation=cv2.INTER_NEAREST)

        image = image.astype(np.float32) / 255.0
        mask = (mask.astype(np.float32) / 255.0)
        mask = (mask > 0.5).astype(np.float32)

        image = np.transpose(image, (2, 0, 1))
        mask = np.expand_dims(mask, axis=0)

        return torch.from_numpy(image), torch.from_numpy(mask)


def make_loaders(
    train_pairs: Sequence[Tuple[str, str]],
    val_pairs: Sequence[Tuple[str, str]],
    test_pairs: Sequence[Tuple[str, str]],
    image_size: int = 128,
    batch_size: int = 8,
    num_workers: int = 0,
):
    train_ds = SaliencyDataset(train_pairs, image_size=image_size, augment=True)
    val_ds = SaliencyDataset(val_pairs, image_size=image_size, augment=False)
    test_ds = SaliencyDataset(test_pairs, image_size=image_size, augment=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader, test_loader
