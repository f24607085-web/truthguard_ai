"""Command-line functional prototype for TruthGuard AI.

Automatically supports both:
  - FaceForensics++ EfficientNet-B0 (224x224 RGB) checkpoints trained on Kaggle
  - Legacy Compact CNN (64x64 grayscale) checkpoints from Olivetti baseline

Example:
    python -m src.app.cli_demo --text "BREAKING!! Secret cure EXPOSED!!"
    python -m src.app.cli_demo --text "Official report..." --image face.jpg
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from typing import Optional

import torch

from src.config import DEFAULT_CONFIG
from src.data.image_dataset import preprocess_external_image
from src.data.text_dataset import TextPipeline
from src.models.fusion_scorer import calculate_final_risk
from src.models.image_model import load_visual_model
from src.models.text_model import TextMisinformationMLP
from src.utils import configure_cpu_runtime, get_device


def score_submission(
    text: Optional[str] = None,
    image_path: Optional[str] = None,
) -> dict:
    """Run trained text and/or visual neural models and compute Final Risk Score."""
    cfg = DEFAULT_CONFIG
    device = get_device()
    configure_cpu_runtime(device)
    p_text: Optional[float] = None
    p_image: Optional[float] = None
    visual_meta: Optional[dict] = None

    if text and text.strip():
        pipeline = TextPipeline.load(str(cfg.paths.text_vectorizer))
        features = pipeline.transform([text.strip()])
        model = TextMisinformationMLP(
            input_dim=features.shape[1],
            hidden_dims=cfg.text.hidden_dims,
            dropout=cfg.text.dropout,
        )
        model.load_state_dict(torch.load(cfg.paths.text_checkpoint, map_location=device))
        model.to(device).eval()
        tensor = torch.tensor(features, dtype=torch.float32, device=device)
        p_text = float(model.predict_proba(tensor).item())

    if image_path:
        vis_model, spec = load_visual_model(
            cfg.paths.image_checkpoint,
            device=device,
            base_channels=cfg.image.base_channels,
            dropout=cfg.image.dropout,
        )
        img_tensor = preprocess_external_image(
            image_path,
            image_size=spec.image_size,
            in_channels=spec.in_channels,
        ).to(device)
        p_image = float(vis_model.predict_proba(img_tensor).item())
        visual_meta = asdict(spec)

    assessment = asdict(calculate_final_risk(p_text, p_image, cfg.fusion))
    if visual_meta is not None:
        assessment["visual_model"] = visual_meta
    return assessment


def main() -> None:
    parser = argparse.ArgumentParser(description="TruthGuard AI Multimodal Review Assistant CLI")
    parser.add_argument("--text", type=str, default=None, help="Headline or claim text to inspect.")
    parser.add_argument("--image", type=str, default=None, help="Path to face/media image file.")
    args = parser.parse_args()

    if not args.text and not args.image:
        parser.error("Provide at least --text or --image.")

    result = score_submission(text=args.text, image_path=args.image)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()