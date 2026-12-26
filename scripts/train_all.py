"""Train both TruthGuard AI neural networks end-to-end with fixed seeds."""

from __future__ import annotations

from dataclasses import asdict
from torch.utils.data import DataLoader

from src.config import DEFAULT_CONFIG
from src.data.image_dataset import build_image_splits
from src.data.text_dataset import build_text_splits
from src.models.image_model import DeepfakeArtifactCNN
from src.models.text_model import TextMisinformationMLP
from src.training.evaluator import compute_binary_metrics, predict_loader
from src.training.trainer import train_binary_model
from src.utils import count_trainable_parameters, get_device, save_json, set_global_seed


def main() -> None:
    cfg = DEFAULT_CONFIG
    set_global_seed(cfg.seed)
    device = get_device()
    cfg.paths.artifacts_dir.mkdir(parents=True, exist_ok=True)
    print(f"[TruthGuard AI] Training on device: {device} (seed={cfg.seed})")

    tr_txt, val_txt, te_txt, pipeline = build_text_splits(cfg.text, seed=cfg.seed)
    pipeline.save(str(cfg.paths.text_vectorizer))
    txt_model = TextMisinformationMLP(input_dim=tr_txt.features.shape[1], hidden_dims=cfg.text.hidden_dims, dropout=cfg.text.dropout)
    txt_history = train_binary_model(
        model=txt_model,
        train_loader=DataLoader(tr_txt, batch_size=cfg.text.batch_size, shuffle=True),
        val_loader=DataLoader(val_txt, batch_size=cfg.text.batch_size),
        device=device, epochs=cfg.text.epochs, learning_rate=cfg.text.learning_rate,
        weight_decay=cfg.text.weight_decay, checkpoint_path=cfg.paths.text_checkpoint,
    )
    txt_probs, txt_targets, txt_lat = predict_loader(txt_model, DataLoader(te_txt, batch_size=cfg.text.batch_size), device)
    txt_metrics = compute_binary_metrics(txt_targets, txt_probs)

    tr_img, val_img, te_img = build_image_splits(cfg.image, seed=cfg.seed)
    img_model = DeepfakeArtifactCNN(base_channels=cfg.image.base_channels, dropout=cfg.image.dropout)
    img_history = train_binary_model(
        model=img_model,
        train_loader=DataLoader(tr_img, batch_size=cfg.image.batch_size, shuffle=True),
        val_loader=DataLoader(val_img, batch_size=cfg.image.batch_size),
        device=device, epochs=cfg.image.epochs, learning_rate=cfg.image.learning_rate,
        weight_decay=cfg.image.weight_decay, checkpoint_path=cfg.paths.image_checkpoint,
    )
    img_probs, img_targets, img_lat = predict_loader(img_model, DataLoader(te_img, batch_size=cfg.image.batch_size), device)
    img_metrics = compute_binary_metrics(img_targets, img_probs)

    save_json({
        "device": str(device),
        "seed": cfg.seed,
        "text_model": {"params": count_trainable_parameters(txt_model), "latency_ms": txt_lat, "metrics": txt_metrics, "history": asdict(txt_history)},
        "image_model": {"params": count_trainable_parameters(img_model), "latency_ms": img_lat, "metrics": img_metrics, "history": asdict(img_history)},
    }, cfg.paths.metrics_json)
    print(f"[Done] Metrics saved to {cfg.paths.metrics_json}")


if __name__ == "__main__":
    main()