"""Reusable PyTorch binary classifier trainer with early stopping."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader


@dataclass
class TrainingHistory:
    train_losses: list[float] = field(default_factory=list)
    val_losses: list[float] = field(default_factory=list)
    train_accs: list[float] = field(default_factory=list)
    val_accs: list[float] = field(default_factory=list)
    best_epoch: int = 0
    best_val_loss: float = float("inf")
    elapsed_seconds: float = 0.0


def _epoch_pass(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, float]:
    is_train = optimizer is not None
    model.train(is_train)
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)
        if is_train:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(is_train):
            logits = model(inputs)
            loss = criterion(logits, targets)
            if is_train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                optimizer.step()
        preds = (torch.sigmoid(logits) >= 0.5).float()
        batch_size = targets.size(0)
        total_loss += float(loss.item()) * batch_size
        total_correct += int((preds == targets).sum().item())
        total_samples += batch_size

    return total_loss / max(total_samples, 1), total_correct / max(total_samples, 1)


def train_binary_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int = 25,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 6,
    checkpoint_path: Path | None = None,
) -> TrainingHistory:
    model.to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = TrainingHistory()
    best_weights = copy.deepcopy(model.state_dict())
    epochs_without_improve = 0
    start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = _epoch_pass(model, train_loader, criterion, device, optimizer=optimizer)
        val_loss, val_acc = _epoch_pass(model, val_loader, criterion, device, optimizer=None)
        scheduler.step()
        history.train_losses.append(round(tr_loss, 5))
        history.val_losses.append(round(val_loss, 5))
        history.train_accs.append(round(tr_acc, 5))
        history.val_accs.append(round(val_acc, 5))

        if val_loss < history.best_val_loss - 1e-4:
            history.best_val_loss = round(val_loss, 5)
            history.best_epoch = epoch
            best_weights = copy.deepcopy(model.state_dict())
            epochs_without_improve = 0
        else:
            epochs_without_improve += 1
            if epochs_without_improve >= patience:
                break

    model.load_state_dict(best_weights)
    history.elapsed_seconds = round(time.perf_counter() - start, 3)
    if checkpoint_path is not None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(best_weights, checkpoint_path)
    return history