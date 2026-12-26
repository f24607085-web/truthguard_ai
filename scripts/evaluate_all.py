"""Evaluate saved TruthGuard AI models and demonstrate multimodal fusion."""

from __future__ import annotations

import json
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.config import DEFAULT_CONFIG
from src.data.image_dataset import build_image_splits
from src.data.text_dataset import build_text_splits
from src.models.fusion_scorer import calculate_final_risk
from src.models.image_model import DeepfakeArtifactCNN
from src.models.text_model import TextMisinformationMLP
from src.training.evaluator import compute_binary_metrics, predict_loader
from src.utils import get_device, set_global_seed


def main() -> None:
    cfg = DEFAULT_CONFIG
    set_global_seed(cfg.seed)
    device = get_device()

    _, _, te_txt, _ = build_text_splits(cfg.text, seed=cfg.seed)
    _, _, te_img = build_image_splits(cfg.image, seed=cfg.seed)

    txt_model = TextMisinformationMLP(input_dim=te_txt.features.shape[1], hidden_dims=cfg.text.hidden_dims, dropout=cfg.text.dropout)
    txt_model.load_state_dict(torch.load(cfg.paths.text_checkpoint, map_location=device))
    txt_probs, txt_y, _ = predict_loader(txt_model, DataLoader(te_txt, batch_size=64), device)

    img_model = DeepfakeArtifactCNN(base_channels=cfg.image.base_channels, dropout=cfg.image.dropout)
    img_model.load_state_dict(torch.load(cfg.paths.image_checkpoint, map_location=device))
    img_probs, img_y, _ = predict_loader(img_model, DataLoader(te_img, batch_size=32), device)

    rng = np.random.default_rng(cfg.seed)
    txt_pos, txt_neg = txt_probs[txt_y == 1], txt_probs[txt_y == 0]
    img_pos, img_neg = img_probs[img_y == 1], img_probs[img_y == 0]
    n_pairs = min(len(txt_pos), len(txt_neg), len(img_pos), len(img_neg))

    fusion_probs: list[float] = []
    fusion_labels: list[int] = []
    for i in range(n_pairs):
        neg = calculate_final_risk(float(txt_neg[i]), float(img_neg[i]), cfg.fusion)
        pos = calculate_final_risk(float(txt_pos[i]), float(img_pos[i]), cfg.fusion)
        fusion_probs.extend([neg.final_score / 100.0, pos.final_score / 100.0])
        fusion_labels.extend([0, 1])

    order = rng.permutation(len(fusion_labels))
    print(json.dumps({
        "text_only": compute_binary_metrics(txt_y, txt_probs),
        "image_only": compute_binary_metrics(img_y, img_probs),
        "multimodal_fusion": compute_binary_metrics(np.array(fusion_labels)[order], np.array(fusion_probs)[order]),
    }, indent=2))


if __name__ == "__main__":
    main()