"""Reproducibility, device selection, and JSON artifact helpers."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch


def set_global_seed(seed: int = 42) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for repeatability."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Select CUDA GPU if available, Apple MPS on macOS, or CPU fallback."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def count_trainable_parameters(model: torch.nn.Module) -> int:
    """Return total number of trainable scalar parameters in a PyTorch model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_json(data: dict[str, Any], path: Path) -> None:
    """Write a dictionary cleanly as UTF-8 formatted JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)


def load_json(path: Path) -> dict[str, Any]:
    """Read a UTF-8 JSON file into a dictionary."""
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)