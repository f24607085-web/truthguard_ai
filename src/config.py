"""Central configuration for TruthGuard AI.

All hyperparameters, dataset parameters, artifact paths, and risk-fusion
weights live in frozen dataclasses so every training and evaluation run is
auditable and reproducible.
"""

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class PathConfig:
    """Filesystem locations for checkpoints, vectorizers, and reports."""

    artifacts_dir: Path = Path("artifacts")
    text_checkpoint: Path = Path("artifacts/text_mlp.pt")
    text_vectorizer: Path = Path("artifacts/text_pipeline.joblib")
    image_checkpoint: Path = Path("artifacts/image_cnn.pt")
    metrics_json: Path = Path("artifacts/evaluation_metrics.json")


@dataclass(frozen=True)
class TextConfig:
    """Hyperparameters for the text misinformation Residual MLP."""

    categories: tuple[str, ...] = (
        "sci.med",
        "sci.space",
        "talk.politics.misc",
        "misc.forsale",
        "comp.sys.mac.hardware",
    )
    max_samples_per_class: int = 320
    tfidf_max_features: int = 5000
    svd_components: int = 128
    linguistic_features: int = 8
    hidden_dims: tuple[int, int] = (128, 64)
    dropout: float = 0.25
    epochs: int = 25
    batch_size: int = 64
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4


@dataclass(frozen=True)
class ImageConfig:
    """Hyperparameters for visual deepfake detection (FaceForensics++ RGB or Olivetti fallback)."""

    # Active architecture: "efficientnet_b0" (224x224 RGB) for Kaggle FaceForensics++,
    # or "compact_cnn" (64x64 grayscale) for fast CPU Olivetti baseline.
    arch: str = "efficientnet_b0"
    dataset_source: str = "faceforensics"

    # LOCAL folder for videos (used only if extracting locally, NOT on Kaggle).
    ffpp_raw_dir: Path = Path("data/faceforensics")
    ffpp_frames_dir: Path = Path("data/ffpp_frames")
    ffpp_frames_per_video: int = 6
    ffpp_max_videos_per_class: int = 300

    image_size: int = 224
    in_channels: int = 3
    imagenet_mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    imagenet_std: tuple[float, float, float] = (0.229, 0.224, 0.225)

    train_ratio: float = 0.70
    val_ratio: float = 0.15
    train_subjects_end: int = 28  # Olivetti fallback: 0..27 train
    val_subjects_end: int = 34    # Olivetti fallback: 28..33 val; 34..39 test

    base_channels: int = 16
    dropout: float = 0.30
    epochs: int = 10
    batch_size: int = 32
    learning_rate: float = 3e-4
    weight_decay: float = 1e-2


@dataclass(frozen=True)
class FusionConfig:
    """Explainable Final Risk Score parameters (0 to 100 scale)."""

    text_weight: float = 0.50
    image_weight: float = 0.50
    synergy_gamma: float = 0.10
    agreement_threshold: float = 0.50
    low_max: float = 34.0
    moderate_max: float = 64.0


@dataclass(frozen=True)
class AppConfig:
    """Top-level immutable configuration container."""

    seed: int = 42
    paths: PathConfig = field(default_factory=PathConfig)
    text: TextConfig = field(default_factory=TextConfig)
    image: ImageConfig = field(default_factory=ImageConfig)
    fusion: FusionConfig = field(default_factory=FusionConfig)


DEFAULT_CONFIG = AppConfig()