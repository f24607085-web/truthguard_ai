"""Evaluation metrics, temperature calibration, and benchmark reporting."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score, brier_score_loss, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score,
)
import torch
from torch import nn
from torch.utils.data import DataLoader


@torch.no_grad()
def predict_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, float]:
    model.eval()
    model.to(device)
    probs_list: list[np.ndarray] = []
    targets_list: list[np.ndarray] = []
    total_samples = 0

    start = time.perf_counter()
    for inputs, targets in loader:
        probs_list.append(torch.sigmoid(model(inputs.to(device))).cpu().numpy())
        targets_list.append(targets.numpy())
        total_samples += len(targets)
    latency_ms = (time.perf_counter() - start) * 1000.0 / max(total_samples, 1)
    return np.concatenate(probs_list), np.concatenate(targets_list), round(latency_ms, 4)


def compute_binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    y_pred = (y_prob >= threshold).astype(int)
    y_int = y_true.astype(int)
    cm = confusion_matrix(y_int, y_pred, labels=[0, 1])
    return {
        "accuracy": round(float(accuracy_score(y_int, y_pred)), 4),
        "precision": round(float(precision_score(y_int, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_int, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_int, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_int, y_prob)), 4),
        "brier_score": round(float(brier_score_loss(y_int, y_prob)), 4),
        "confusion_matrix": {"tn": int(cm[0, 0]), "fp": int(cm[0, 1]), "fn": int(cm[1, 0]), "tp": int(cm[1, 1])},
        "threshold": threshold,
    }