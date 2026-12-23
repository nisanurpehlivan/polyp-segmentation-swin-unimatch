"""Dataset verification, JPEG mask cleaning, stratified splitting, and dual-stream augmentations."""

import random
import subprocess
import zipfile
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage
from sklearn.model_selection import train_test_split

import torch
from torch.utils.data import Dataset
from torchvision import transforms
import torchvision.transforms.functional as TF

IMG_SIZE = 256
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

_COLOR_JITTER_WEAK = transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.12, hue=0.02)
_COLOR_JITTER_STRONG = transforms.ColorJitter(brightness=0.35, contrast=0.35, saturation=0.30, hue=0.05)


def size_bucket(area_pct: float) -> str:
    if area_pct < 5.0:
        return "Small (<5%)"
    if area_pct <= 15.0:
        return "Medium (5-15%)"
    return "Large (>15%)"


def ensure_kvasir_seg(data_dir: Path) -> Path:
    """Downloads and extracts Kvasir-SEG (~44 MB) if not already present."""
    if not (data_dir / "images").exists():
        data_dir.parent.mkdir(parents=True, exist_ok=True)
        zip_path = data_dir.parent / "kvasir-seg.zip"
        print("Downloading Kvasir-SEG dataset (~44 MB)...")
        subprocess.run(
            ["curl", "-L", "-o", str(zip_path), "https://datasets.simula.no/downloads/kvasir-seg.zip"],
            check=True,
        )
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(data_dir.parent)
    return data_dir


def load_and_split_kvasir(
    data_dir: Path,
    img_size: int = IMG_SIZE,
    seed: int = 42,
    labeled_fraction: float = 0.20,
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame, Dict[str, np.ndarray]]:
    """Audits all 1,000 Kvasir-SEG pairs, cleans JPEG mask artifacts (>127), caches resized
    uint8 arrays in RAM, and performs stratified zero-leakage train/val/test + labeled/unlabeled splits.
    """
    ensure_kvasir_seg(data_dir)
    img_paths = sorted((data_dir / "images").glob("*.jpg"))
    mask_paths = sorted((data_dir / "masks").glob("*.jpg"))
    assert len(img_paths) == len(mask_paths) == 1000, f"Expected 1000 pairs, got {len(img_paths)}/{len(mask_paths)}"
    assert [p.name for p in img_paths] == [p.name for p in mask_paths], "Image/mask filename mismatch!"

    records = []
    all_images = np.zeros((len(img_paths), img_size, img_size, 3), dtype=np.uint8)
    all_masks = np.zeros((len(img_paths), img_size, img_size), dtype=np.uint8)

    for i, (img_p, msk_p) in enumerate(zip(img_paths, mask_paths)):
        with Image.open(img_p) as im, Image.open(msk_p) as mk:
            w, h = im.size
            assert (w, h) == mk.size, f"Size mismatch for {img_p.name}"
            mk_gray = np.array(mk.convert("L"), dtype=np.uint8)
            bin_mask = (mk_gray > 127).astype(np.uint8)
            polyp_pct = float(bin_mask.mean()) * 100.0
            _, num_comp = ndimage.label(bin_mask)

            all_images[i] = np.array(im.convert("RGB").resize((img_size, img_size), Image.BILINEAR), dtype=np.uint8)
            mk_resized = np.array(
                Image.fromarray(bin_mask * 255).resize((img_size, img_size), Image.NEAREST), dtype=np.uint8
            )
            all_masks[i] = (mk_resized > 127).astype(np.uint8)

            records.append(
                {
                    "filename": img_p.name,
                    "width": w,
                    "height": h,
                    "aspect_ratio": round(w / h, 3),
                    "polyp_area_pct": round(polyp_pct, 3),
                    "num_regions": int(num_comp),
                }
            )

    eda_df = pd.DataFrame(records)
    eda_df["size_group"] = eda_df["polyp_area_pct"].apply(size_bucket)
    eda_df["area_quartile"] = pd.qcut(eda_df["polyp_area_pct"], q=4, labels=False)

    all_idx = np.arange(len(eda_df))
    train_idx, temp_idx = train_test_split(
        all_idx, test_size=0.30, random_state=seed, stratify=eda_df["area_quartile"]
    )
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=0.50, random_state=seed, stratify=eda_df.loc[temp_idx, "area_quartile"]
    )
    labeled_idx, unlabeled_idx = train_test_split(
        train_idx,
        test_size=round(1.0 - labeled_fraction, 4),
        random_state=seed,
        stratify=eda_df.loc[train_idx, "area_quartile"],
    )

    assert len(set(train_idx) & set(val_idx)) == 0
    assert len(set(train_idx) & set(test_idx)) == 0
    assert len(set(val_idx) & set(test_idx)) == 0
    assert len(set(labeled_idx) & set(unlabeled_idx)) == 0

    splits = {
        "train": train_idx,
        "labeled": labeled_idx,
        "unlabeled": unlabeled_idx,
        "val": val_idx,
        "test": test_idx,
    }
    return all_images, all_masks, eda_df, splits


def normalize_img(img_t: torch.Tensor) -> torch.Tensor:
    return (img_t - IMAGENET_MEAN) / IMAGENET_STD


def paired_weak_augment(img_t: torch.Tensor, mask_t: torch.Tensor, img_size: int = IMG_SIZE):
    """Spatially synchronized geometric augmentations for image and mask."""
    if random.random() < 0.5:
        img_t, mask_t = TF.hflip(img_t), TF.hflip(mask_t)
    if random.random() < 0.5:
        img_t, mask_t = TF.vflip(img_t), TF.vflip(mask_t)
    k = random.randint(0, 3)
    if k > 0:
        img_t = torch.rot90(img_t, k, dims=[1, 2])
        mask_t = torch.rot90(mask_t, k, dims=[1, 2])
    if random.random() < 0.5:
        scale = random.uniform(0.85, 1.0)
        crop_sz = int(img_size * scale)
        top = random.randint(0, img_size - crop_sz)
        left = random.randint(0, img_size - crop_sz)
        img_t = TF.resized_crop(
            img_t, top, left, crop_sz, crop_sz, [img_size, img_size],
            interpolation=TF.InterpolationMode.BILINEAR, antialias=True
        )
        mask_t = TF.resized_crop(
            mask_t, top, left, crop_sz, crop_sz, [img_size, img_size],
            interpolation=TF.InterpolationMode.NEAREST
        )
    return img_t, mask_t


def strong_photometric_augment(img_t: torch.Tensor, apply_cutout: bool = False, img_size: int = IMG_SIZE):
    """Photometric perturbations preserving exact spatial alignment with weak Teacher pseudo-labels."""
    out = _COLOR_JITTER_STRONG(img_t)
    if random.random() < 0.2:
        out = TF.rgb_to_grayscale(out, num_output_channels=3)
    if random.random() < 0.45:
        out = TF.gaussian_blur(out, kernel_size=[5, 5], sigma=[0.3, 1.6])
    if random.random() < 0.45:
        out = (out + torch.randn_like(out) * 0.025).clamp(0.0, 1.0)
    if apply_cutout and random.random() < 0.45:
        eh, ew = random.randint(24, 56), random.randint(24, 56)
        ey, ex = random.randint(0, img_size - eh), random.randint(0, img_size - ew)
        out = out.clone()
        out[:, ey : ey + eh, ex : ex + ew] = out.mean(dim=(1, 2), keepdim=True)
    return out


class PolypSupervisedDataset(Dataset):
    def __init__(self, images: np.ndarray, masks: np.ndarray, indices: np.ndarray, augment: bool = False, repeat: int = 1):
        self.images = images
        self.masks = masks
        self.indices = np.tile(indices, repeat)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        idx = int(self.indices[i])
        img_t = torch.from_numpy(self.images[idx]).permute(2, 0, 1).float() / 255.0
        msk_t = torch.from_numpy(self.masks[idx]).unsqueeze(0).float()
        if self.augment:
            img_t, msk_t = paired_weak_augment(img_t, msk_t, img_size=img_t.shape[1])
            if random.random() < 0.5:
                img_t = _COLOR_JITTER_WEAK(img_t)
        return normalize_img(img_t), msk_t, idx


class PolypUnlabeledDualViewDataset(Dataset):
    """Mean Teacher unlabeled dataset returning spatially aligned (weak, strong) views."""

    def __init__(self, images: np.ndarray, indices: np.ndarray):
        self.images = images
        self.indices = indices

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        idx = int(self.indices[i])
        img_t = torch.from_numpy(self.images[idx]).permute(2, 0, 1).float() / 255.0
        h = img_t.shape[1]
        w_raw, _ = paired_weak_augment(img_t, torch.zeros((1, h, h)), img_size=h)
        s_raw = strong_photometric_augment(w_raw, apply_cutout=True, img_size=h)
        return normalize_img(w_raw), normalize_img(s_raw), idx


class PolypUnlabeledUniMatchDataset(Dataset):
    """UniMatch (CVPR 2023) dual-stream unlabeled dataset returning (weak, strong_1, strong_2)."""

    def __init__(self, images: np.ndarray, indices: np.ndarray):
        self.images = images
        self.indices = indices

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        idx = int(self.indices[i])
        img_t = torch.from_numpy(self.images[idx]).permute(2, 0, 1).float() / 255.0
        h = img_t.shape[1]
        w_raw, _ = paired_weak_augment(img_t, torch.zeros((1, h, h)), img_size=h)
        s1_raw = strong_photometric_augment(w_raw, apply_cutout=False, img_size=h)
        s2_raw = strong_photometric_augment(w_raw, apply_cutout=False, img_size=h)
        return normalize_img(w_raw), normalize_img(s1_raw), normalize_img(s2_raw), idx
