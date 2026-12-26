"""Visual deepfake detection architectures and smart checkpoint loader.

Supports BOTH:
  1. `FaceForensicsEfficientNet` — Pretrained EfficientNet-B0 (224x224 RGB),
     recommended for real FaceForensics++ training on Kaggle T4 GPU.
  2. `DeepfakeArtifactCNN` — Compact 3-stage CNN (64x64 grayscale), kept for
     full backward compatibility with the fast Olivetti CPU baseline.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn


@dataclass(frozen=True)
class LoadedVisualSpec:
    """Metadata describing the loaded visual manipulation detector."""

    arch: str
    image_size: int
    in_channels: int
    dataset_label: str


class ConvBlock(nn.Module):
    """Convolution -> BatchNorm -> GELU -> MaxPool building block."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
            nn.MaxPool2d(kernel_size=2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DeepfakeArtifactCNN(nn.Module):
    """Lightweight grayscale CNN kept for backward compatibility with Olivetti baseline."""

    def __init__(self, base_channels: int = 16, dropout: float = 0.30) -> None:
        super().__init__()
        c1, c2, c3 = base_channels, base_channels * 2, base_channels * 4

        self.features = nn.Sequential(
            ConvBlock(1, c1),   # 64x64 -> 32x32
            ConvBlock(c1, c2),  # 32x32 -> 16x16
            ConvBlock(c2, c3),  # 16x16 -> 8x8
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(c3, c2),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(c2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.features(x)
        pooled = self.pool(feat)
        return self.head(pooled).squeeze(-1)

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
        logits = self.forward(x) / max(temperature, 1e-4)
        return torch.sigmoid(logits)


class FaceForensicsEfficientNet(nn.Module):
    """Transfer-learning EfficientNet-B0 classifier for 224x224 RGB face crops."""

    def __init__(self, pretrained: bool = False, dropout: float = 0.30) -> None:
        super().__init__()
        from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

        weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
        backbone = efficientnet_b0(weights=weights)
        in_features = backbone.classifier[1].in_features  # 1280
        backbone.classifier = nn.Sequential(
            nn.Dropout(p=dropout, inplace=True),
            nn.Linear(in_features, 1),
        )
        self.backbone = backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return unnormalized deepfake logits of shape (batch,)."""
        return self.backbone(x).squeeze(-1)

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
        """Return probability of visual manipulation in [0, 1]."""
        logits = self.forward(x) / max(temperature, 1e-4)
        return torch.sigmoid(logits)


def _safe_torch_load(path: Path, device: torch.device) -> Any:
    """Load a trusted local checkpoint across PyTorch 2.0–2.16+ safely."""
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=device)


def load_visual_model(
    checkpoint_path: Path | str,
    device: torch.device,
    base_channels: int = 16,
    dropout: float = 0.30,
) -> tuple[nn.Module, LoadedVisualSpec]:
    """Auto-detect and load either EfficientNet-B0 (224x224 RGB) or legacy CNN (64x64 Gray)."""
    raw = _safe_torch_load(Path(checkpoint_path), device)

    if isinstance(raw, dict) and "state_dict" in raw:
        arch = str(raw.get("arch", "efficientnet_b0")).lower()
        state_dict = raw["state_dict"]
        image_size = int(raw.get("image_size", 224 if "efficientnet" in arch else 64))
        in_channels = int(raw.get("in_channels", 3 if "efficientnet" in arch else 1))
        dataset_label = str(raw.get("dataset", "FaceForensics++ (Kaggle subset)"))
        dropout_val = float(raw.get("dropout", dropout))
    else:
        state_dict = raw
        keys = set(state_dict.keys())
        if any(k.startswith("backbone.") for k in keys):
            arch = "efficientnet_b0"
            image_size = 224
            in_channels = 3
            dataset_label = "FaceForensics++ (Kaggle subset)"
        else:
            arch = "compact_cnn"
            image_size = 64
            in_channels = 1
            dataset_label = "Olivetti Synthetic Baseline"
        dropout_val = dropout

    if arch == "efficientnet_b0":
        model: nn.Module = FaceForensicsEfficientNet(pretrained=False, dropout=dropout_val)
    elif arch == "compact_cnn":
        model = DeepfakeArtifactCNN(base_channels=base_channels, dropout=dropout_val)
    else:
        raise ValueError(f"Unsupported visual model architecture in checkpoint: {arch}")

    model.load_state_dict(state_dict)
    model.to(device).eval()

    spec = LoadedVisualSpec(
        arch=arch,
        image_size=image_size,
        in_channels=in_channels,
        dataset_label=dataset_label,
    )
    return model, spec