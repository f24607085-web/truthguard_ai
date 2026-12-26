"""Visual manipulation dataset & preprocessing for FaceForensics++ (RGB) and Olivetti.

Supports:
  - 224x224 RGB ImageNet-normalized tensors for EfficientNet-B0 (Kaggle FaceForensics++)
  - 64x64 grayscale tensors for legacy Compact CNN (Olivetti synthetic baseline)
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
from sklearn.datasets import fetch_olivetti_faces
import torch
from torch.utils.data import Dataset

from src.config import ImageConfig

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess_pil_image(
    img: Image.Image,
    image_size: int = 224,
    in_channels: int = 3,
) -> torch.Tensor:
    """Convert any PIL Image to a normalized (1, C, H, W) tensor matching the loaded model."""
    if in_channels == 3:
        rgb = img.convert("RGB").resize((image_size, image_size), Image.Resampling.BILINEAR)
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
        arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
        arr = np.transpose(arr, (2, 0, 1))
        return torch.tensor(arr[None, :, :, :], dtype=torch.float32)

    gray = img.convert("L").resize((image_size, image_size), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.float32) / 255.0
    return torch.tensor(arr[None, None, :, :], dtype=torch.float32)


def preprocess_external_image(
    path: str,
    image_size: int = 224,
    in_channels: int = 3,
) -> torch.Tensor:
    """Load an image file from disk into a (1, C, H, W) inference tensor."""
    with Image.open(path) as img:
        return preprocess_pil_image(img, image_size=image_size, in_channels=in_channels)


def _apply_deepfake_artifacts(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Synthetic artifacts used only for the Olivetti baseline fallback."""
    arr = (image.copy() * 255.0).clip(0, 255).astype(np.uint8)
    pil_img = Image.fromarray(arr, mode="L")
    h, w = image.shape

    if rng.random() < 0.85:
        blurred = pil_img.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(0.9, 1.8))))
        top = int(rng.integers(h // 6, h // 2))
        left = int(rng.integers(w // 6, w // 3))
        box = (left, top, min(w, left + w // 2), min(h, top + h // 3))
        pil_img.paste(blurred.crop(box), box)

    out = np.asarray(pil_img, dtype=np.float32) / 255.0
    if rng.random() < 0.80:
        ph, pw = int(rng.integers(12, 22)), int(rng.integers(14, 26))
        y0 = int(rng.integers(8, h - ph - 6))
        x0 = int(rng.integers(8, w - pw - 6))
        shift = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.06, 0.14))
        out[y0 : y0 + ph, x0 : x0 + pw] = np.clip(out[y0 : y0 + ph, x0 : x0 + pw] + shift, 0.0, 1.0)

    if rng.random() < 0.70:
        for by in range(0, h, 8):
            for bx in range(0, w, 8):
                patch = out[by : by + 8, bx : bx + 8]
                out[by : by + 8, bx : bx + 8] = 0.55 * patch + 0.45 * float(patch.mean())

    noise_std = float(rng.uniform(0.015, 0.04))
    return np.clip(out + rng.normal(0.0, noise_std, size=out.shape), 0.0, 1.0).astype(np.float32)


def _augment_authentic(image: np.ndarray, rng: np.random.Generator, is_train: bool) -> np.ndarray:
    out = image.copy()
    if is_train:
        if rng.random() < 0.5:
            out = np.fliplr(out).copy()
        out = np.clip(out * float(rng.uniform(0.94, 1.06)) + float(rng.uniform(-0.03, 0.03)), 0.0, 1.0)
    return out.astype(np.float32)


class FaceManipulationDataset(Dataset):
    """In-memory PyTorch Dataset returning (C, H, W) tensors and binary labels."""

    def __init__(self, images: np.ndarray, labels: np.ndarray) -> None:
        if images.ndim == 3:
            images = images[:, None, :, :]
        self.images = torch.tensor(images, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.images[idx], self.labels[idx]


def _video_id_from_frame(path: Path) -> str:
    stem = path.stem
    return stem.split("__f", 1)[0] if "__f" in stem else stem


def _load_frame_array(path: Path, image_size: int, in_channels: int) -> np.ndarray:
    with Image.open(path) as img:
        if in_channels == 3:
            rgb = img.convert("RGB").resize((image_size, image_size), Image.Resampling.BILINEAR)
            arr = np.asarray(rgb, dtype=np.float32) / 255.0
            arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
            return np.transpose(arr, (2, 0, 1))
        gray = img.convert("L").resize((image_size, image_size), Image.Resampling.BILINEAR)
        return np.asarray(gray, dtype=np.float32) / 255.0


def _build_faceforensics_splits(
    cfg: ImageConfig,
    seed: int = 42,
) -> tuple[FaceManipulationDataset, FaceManipulationDataset, FaceManipulationDataset]:
    real_dir = cfg.ffpp_frames_dir / "real"
    fake_dir = cfg.ffpp_frames_dir / "fake"
    if not real_dir.exists() or not fake_dir.exists():
        raise FileNotFoundError(
            f"FaceForensics++ extracted frames not found at {cfg.ffpp_frames_dir.resolve()}.\n"
            "Recommended: train on Kaggle GPU using `scripts/kaggle_train_ffpp.py` and copy\n"
            "`image_cnn.pt` into `artifacts/`."
        )

    rng = np.random.default_rng(seed)

    def split_class(folder: Path, label: float) -> tuple[list, list, list]:
        by_video: dict[str, list[Path]] = defaultdict(list)
        for p in sorted(folder.iterdir()):
            if p.suffix.lower() in IMG_EXTS and p.is_file():
                by_video[_video_id_from_frame(p)].append(p)
        video_ids = sorted(by_video.keys())
        if len(video_ids) < 3:
            raise ValueError(f"Need at least 3 distinct videos in {folder}, found {len(video_ids)}.")
        perm = rng.permutation(len(video_ids))
        n_tr = max(1, int(len(video_ids) * cfg.train_ratio))
        n_val = max(1, int(len(video_ids) * cfg.val_ratio))
        tr_ids = [video_ids[i] for i in perm[:n_tr]]
        val_ids = [video_ids[i] for i in perm[n_tr : n_tr + n_val]]
        te_ids = [video_ids[i] for i in perm[n_tr + n_val :]]
        if not te_ids:
            te_ids = [val_ids.pop()]

        def pack(ids: list[str]) -> list[tuple[Path, float]]:
            return [(fp, label) for vid in ids for fp in by_video[vid]]

        return pack(tr_ids), pack(val_ids), pack(te_ids)

    r_tr, r_val, r_te = split_class(real_dir, 0.0)
    f_tr, f_val, f_te = split_class(fake_dir, 1.0)

    def to_dataset(items: list[tuple[Path, float]], is_train: bool, s_seed: int) -> FaceManipulationDataset:
        local_rng = np.random.default_rng(s_seed)
        x_list, y_list = [], []
        for path, label in items:
            arr = _load_frame_array(path, cfg.image_size, cfg.in_channels)
            if is_train and local_rng.random() < 0.5:
                arr = np.flip(arr, axis=-1).copy()
            x_list.append(arr)
            y_list.append(label)
        x_arr = np.stack(x_list, axis=0)
        y_arr = np.array(y_list, dtype=np.float32)
        order = local_rng.permutation(len(y_arr))
        return FaceManipulationDataset(x_arr[order], y_arr[order])

    return (
        to_dataset(r_tr + f_tr, True, seed + 1),
        to_dataset(r_val + f_val, False, seed + 2),
        to_dataset(r_te + f_te, False, seed + 3),
    )


def _build_olivetti_splits(
    cfg: ImageConfig,
    seed: int = 42,
) -> tuple[FaceManipulationDataset, FaceManipulationDataset, FaceManipulationDataset]:
    dataset = fetch_olivetti_faces(shuffle=False)
    images = dataset.images.astype(np.float32)
    subjects = dataset.target

    def make_split(mask: np.ndarray, split_seed: int, is_train: bool) -> FaceManipulationDataset:
        rng = np.random.default_rng(split_seed)
        x_list, y_list = [], []
        copies = 2 if is_train else 1
        for img in images[mask]:
            for _ in range(copies):
                x_list.append(_augment_authentic(img, rng, is_train=is_train))
                y_list.append(0.0)
                base = _augment_authentic(img, rng, is_train=is_train)
                x_list.append(_apply_deepfake_artifacts(base, rng))
                y_list.append(1.0)
        x_arr = np.stack(x_list, axis=0)
        y_arr = np.array(y_list, dtype=np.float32)
        order = rng.permutation(len(y_arr))
        return FaceManipulationDataset(x_arr[order], y_arr[order])

    return (
        make_split(subjects < cfg.train_subjects_end, seed + 10, True),
        make_split((subjects >= cfg.train_subjects_end) & (subjects < cfg.val_subjects_end), seed + 20, False),
        make_split(subjects >= cfg.val_subjects_end, seed + 30, False),
    )


def build_image_splits(
    cfg: ImageConfig,
    seed: int = 42,
) -> tuple[FaceManipulationDataset, FaceManipulationDataset, FaceManipulationDataset]:
    """Dispatch to FaceForensics++ video-disjoint splits or Olivetti baseline."""
    source = cfg.dataset_source.strip().lower()
    if source == "faceforensics":
        return _build_faceforensics_splits(cfg, seed=seed)
    if source == "olivetti":
        return _build_olivetti_splits(cfg, seed=seed)
    raise ValueError(f"Unknown dataset_source '{cfg.dataset_source}'. Use 'faceforensics' or 'olivetti'.")