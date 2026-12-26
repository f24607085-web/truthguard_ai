from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import random
import time

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

# ============================== CONFIG (v2 Regularized) ======================
INPUT_ROOT = Path("/kaggle/input")
WORK_DIR = Path("/kaggle/working")
FRAMES_CACHE = Path("/tmp/ffpp_v2_crops")  # Resumes instantly if re-run

SEED = 42
IMAGE_SIZE = 224
MAX_VIDEOS_PER_CLASS = 600   # 1,200 videos total (2x v1 data)
FRAMES_PER_VIDEO = 5         # 6,000 face crops total

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
BATCH_SIZE = 64
EPOCHS = 12
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 2e-2
DROPOUT = 0.40
LABEL_SMOOTH = 0.05
NUM_WORKERS = 2
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _classify_video(path: Path, root: Path) -> str | None:
    parts = [p.lower() for p in path.relative_to(root).parts[:-1]]
    fake_tokens = ("deepfake", "face2face", "faceswap", "neuraltext", "faceshifter", "manipulat", "synthetic", "fake")
    real_tokens = ("original", "real", "authentic", "pristine", "youtube", "actors")
    has_fake = any(any(tok in seg for tok in fake_tokens) for seg in parts)
    has_real = any(any(tok in seg for tok in real_tokens) for seg in parts)
    if has_fake and not has_real:
        return "fake"
    if has_real and not has_fake:
        return "real"
    for seg in reversed(parts):
        if any(tok in seg for tok in ("deepfake", "face2face", "faceswap", "neuraltext", "faceshifter", "manipulated_sequences", "fake")):
            return "fake"
        if any(tok in seg for tok in ("original_sequences", "original", "real", "pristine", "authentic")):
            return "real"
    return None


def discover_videos(root: Path) -> tuple[list[Path], list[Path]]:
    """Use Path.rglob('*') — proven to traverse Kaggle symlinked /kaggle/input mounts."""
    real_vids, fake_vids = [], []
    print(f"[Scan] Scanning {root} with rglob('*')...", flush=True)
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in VIDEO_EXTS:
            continue
        lbl = _classify_video(p, root)
        if lbl == "real":
            real_vids.append(p)
        elif lbl == "fake":
            fake_vids.append(p)
    print(f"[Scan] Found videos: real={len(real_vids)}, fake={len(fake_vids)}", flush=True)
    if not real_vids or not fake_vids:
        raise RuntimeError(
            f"Expected both real and fake videos under {root}, found real={len(real_vids)}, fake={len(fake_vids)}."
        )
    return real_vids, fake_vids


def _crop_face_rgb(frame_bgr: np.ndarray, detector: cv2.CascadeClassifier, size: int) -> np.ndarray:
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    faces = detector.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(48, 48))
    h, w = frame_bgr.shape[:2]
    if len(faces) > 0:
        x, y, fw, fh = max(faces, key=lambda b: b[2] * b[3])
        pad = int(0.24 * max(fw, fh))
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(w, x + fw + pad), min(h, y + fh + pad)
        crop = frame_bgr[y0:y1, x0:x1]
    else:
        side = min(h, w)
        y0, x0 = (h - side) // 2, (w - side) // 2
        crop = frame_bgr[y0 : y0 + side, x0 : x0 + side]
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)


def extract_frames(videos: list[Path], out_dir: Path, prefix: str, detector: cv2.CascadeClassifier) -> list[tuple[Path, str, float]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    label = 0.0 if prefix == "real" else 1.0
    items: list[tuple[Path, str, float]] = []
    for idx, vid in enumerate(videos):
        vid_id = f"{prefix}_{idx:04d}_{vid.stem}"
        cached = [out_dir / f"{vid_id}__f{fi:02d}.jpg" for fi in range(FRAMES_PER_VIDEO)]
        if all(p.exists() for p in cached):
            items.extend((p, vid_id, label) for p in cached)
        else:
            cap = cv2.VideoCapture(str(vid))
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if total > 0:
                positions = np.linspace(max(0, int(total * 0.10)), max(0, int(total * 0.90)), num=FRAMES_PER_VIDEO, dtype=int)
                for fi, pos in enumerate(positions):
                    out_path = cached[fi]
                    if not out_path.exists():
                        cap.set(cv2.CAP_PROP_POS_FRAMES, int(pos))
                        ok, frame = cap.read()
                        if not ok or frame is None:
                            continue
                        face = _crop_face_rgb(frame, detector, IMAGE_SIZE)
                        cv2.imwrite(str(out_path), face, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                    items.append((out_path, vid_id, label))
            cap.release()
        if (idx + 1) % 25 == 0 or idx + 1 == len(videos):
            print(f"  [{prefix}] {idx + 1}/{len(videos)} videos -> {len(items)} frames", flush=True)
    return items


def split_by_video(items: list[tuple[Path, str, float]], seed: int):
    rng = np.random.default_rng(seed)
    real_g: dict[str, list[tuple[Path, str, float]]] = defaultdict(list)
    fake_g: dict[str, list[tuple[Path, str, float]]] = defaultdict(list)
    for it in items:
        (real_g if it[2] < 0.5 else fake_g)[it[1]].append(it)

    def _split(g):
        keys = sorted(g.keys())
        if len(keys) < 3:
            raise RuntimeError(f"Need at least 3 distinct videos per class, got {len(keys)}.")
        perm = rng.permutation(len(keys))
        n_tr = max(1, int(len(keys) * TRAIN_RATIO))
        n_val = max(1, int(len(keys) * VAL_RATIO))
        pack = lambda idx_arr: [it for i in idx_arr for it in g[keys[i]]]
        tr_p = pack(perm[:n_tr])
        val_p = pack(perm[n_tr : n_tr + n_val])
        te_p = pack(perm[n_tr + n_val :])
        if not te_p:
            te_p = [val_p.pop()]
        return tr_p, val_p, te_p

    r_tr, r_val, r_te = _split(real_g)
    f_tr, f_val, f_te = _split(fake_g)
    tr, val, te = r_tr + f_tr, r_val + f_val, r_te + f_te
    random.Random(seed).shuffle(tr)
    print(f"[Split] train={len(tr)}, val={len(val)}, test={len(te)} (video-disjoint)", flush=True)
    return tr, val, te


class FaceDataset(Dataset):
    def __init__(self, items: list[tuple[Path, str, float]], tfm):
        self.items = items
        self.tfm = tfm

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        path, vid_id, lbl = self.items[idx]
        with Image.open(path) as img:
            x = self.tfm(img.convert("RGB"))
        return x, torch.tensor(lbl, dtype=torch.float32), vid_id


class FaceForensicsEfficientNet(nn.Module):
    def __init__(self, pretrained: bool = True, dropout: float = DROPOUT):
        super().__init__()
        weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
        backbone = efficientnet_b0(weights=weights)
        in_features = backbone.classifier[1].in_features
        backbone.classifier = nn.Sequential(
            nn.Dropout(p=dropout, inplace=True),
            nn.Linear(in_features, 1),
        )
        self.backbone = backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x).squeeze(-1)


def compute_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> dict:
    preds = (probs >= threshold).astype(int)
    y_int = y_true.astype(int)
    tn, fp, fn, tp = confusion_matrix(y_int, preds, labels=[0, 1]).ravel()
    auc = float(roc_auc_score(y_int, probs)) if len(np.unique(y_int)) > 1 else 0.0
    return {
        "accuracy": round(float(accuracy_score(y_int, preds)), 4),
        "precision": round(float(precision_score(y_int, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_int, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_int, preds, zero_division=0)), 4),
        "roc_auc": round(auc, 4),
        "brier_score": round(float(brier_score_loss(y_int, probs)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "threshold": threshold,
    }


def video_level_aggregate(vid_ids: list[str], y_true: np.ndarray, probs: np.ndarray):
    gp = defaultdict(list)
    gy = {}
    for v, y, p in zip(vid_ids, y_true, probs):
        gp[v].append(float(p))
        gy[v] = float(y)
    keys = sorted(gp.keys())
    return np.array([gy[k] for k in keys]), np.array([np.mean(gp[k]) for k in keys])


def save_report_plot(history: dict, cm_dict: dict, out_path: Path, title_suffix: str) -> None:
    plt.style.use("dark_background")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), facecolor="#090d16")
    epochs = range(1, len(history["train_loss"]) + 1)
    for ax in axes:
        ax.set_facecolor("#0f1623")
        for spine in ax.spines.values():
            spine.set_color("#1f2a3d")

    axes[0].plot(epochs, history["train_loss"], label="Train Loss", color="#38bdf8", lw=2.2)
    axes[0].plot(epochs, history["val_loss"], label="Val Loss", color="#f59e0b", lw=2.2)
    axes[0].set_title("BCE Loss (Regularized EfficientNet-B0)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].legend(frameon=False)
    axes[0].grid(alpha=0.18)

    axes[1].plot(epochs, history["val_acc"], label="Val Frame Acc", color="#14b8a6", lw=2.2)
    axes[1].plot(epochs, history["val_auc"], label="Val Frame AUC", color="#a78bfa", lw=2.2)
    axes[1].plot(epochs, history["val_vid_auc"], label="Val Video AUC", color="#38bdf8", lw=2.0, ls="--")
    axes[1].set_title("Validation Accuracy & ROC-AUC", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylim(0.45, 1.02)
    axes[1].legend(frameon=False)
    axes[1].grid(alpha=0.18)

    mat = np.array([[cm_dict["tn"], cm_dict["fp"]], [cm_dict["fn"], cm_dict["tp"]]])
    axes[2].imshow(mat, cmap="YlGnBu")
    axes[2].set_xticks([0, 1], ["Pred Real", "Pred Fake"])
    axes[2].set_yticks([0, 1], ["True Real", "True Fake"])
    axes[2].set_title(f"Test Confusion Matrix ({title_suffix})", fontsize=11, fontweight="bold")
    for i in range(2):
        for j in range(2):
            axes[2].text(
                j, i, str(mat[i, j]), ha="center", va="center", fontsize=16, fontweight="bold",
                color="#090d16" if mat[i, j] > mat.max() * 0.5 else "#f8fafc",
            )

    plt.tight_layout()
    plt.savefig(out_path, dpi=180, facecolor="#090d16")
    plt.close()


def main() -> None:
    set_seed(SEED)
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(f"[TruthGuard AI v2] Device={device} | AMP={use_amp} | Target={MAX_VIDEOS_PER_CLASS}R + {MAX_VIDEOS_PER_CLASS}F videos", flush=True)

    real_vids, fake_vids = discover_videos(INPUT_ROOT)
    rng = random.Random(SEED)
    rng.shuffle(real_vids)
    rng.shuffle(fake_vids)
    n_v = min(MAX_VIDEOS_PER_CLASS, len(real_vids), len(fake_vids))

    detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    items = (
        extract_frames(real_vids[:n_v], FRAMES_CACHE / "real", "real", detector)
        + extract_frames(fake_vids[:n_v], FRAMES_CACHE / "fake", "fake", detector)
    )
    if not items:
        raise RuntimeError("No frames were extracted from the discovered videos.")
    tr_items, val_items, te_items = split_by_video(items, SEED)

    train_tfm = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(0.5),
        transforms.RandomAffine(degrees=10, translate=(0.06, 0.06), scale=(0.90, 1.10)),
        transforms.ColorJitter(brightness=0.22, contrast=0.22, saturation=0.18, hue=0.04),
        transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5))], p=0.25),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.20, scale=(0.02, 0.12)),
    ])
    eval_tfm = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    tr_loader = DataLoader(FaceDataset(tr_items, train_tfm), batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=use_amp)
    val_loader = DataLoader(FaceDataset(val_items, eval_tfm), batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=use_amp)
    te_loader = DataLoader(FaceDataset(te_items, eval_tfm), batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=use_amp)

    model = FaceForensicsEfficientNet(pretrained=True, dropout=DROPOUT).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_score = -1.0
    ckpt_path = WORK_DIR / "image_cnn.pt"
    history = {"train_loss": [], "val_loss": [], "val_acc": [], "val_auc": [], "val_vid_auc": []}

    for epoch in range(1, EPOCHS + 1):
        t0 = time.perf_counter()
        model.train()
        tr_loss_sum, tr_n = 0.0, 0
        for x, y, _ in tr_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            y_smooth = y * (1.0 - LABEL_SMOOTH) + 0.5 * LABEL_SMOOTH
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(x)
                loss = criterion(logits, y_smooth)
            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            tr_loss_sum += float(loss.item()) * len(y)
            tr_n += len(y)
        scheduler.step()

        model.eval()
        val_loss_sum, val_n = 0.0, 0
        vp_list, vy_list, vv_list = [], [], []
        with torch.no_grad():
            for x, y, vids in val_loader:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits = model(x)
                    loss = criterion(logits, y)
                val_loss_sum += float(loss.item()) * len(y)
                val_n += len(y)
                vp_list.append(torch.sigmoid(logits).float().cpu().numpy())
                vy_list.append(y.cpu().numpy())
                vv_list.extend(list(vids))

        tr_loss = tr_loss_sum / max(tr_n, 1)
        val_loss = val_loss_sum / max(val_n, 1)
        vp, vy = np.concatenate(vp_list), np.concatenate(vy_list)
        vm = compute_metrics(vy, vp)
        v_y, v_p = video_level_aggregate(vv_list, vy, vp)
        v_auc = compute_metrics(v_y, v_p)["roc_auc"]

        history["train_loss"].append(round(tr_loss, 4))
        history["val_loss"].append(round(val_loss, 4))
        history["val_acc"].append(vm["accuracy"])
        history["val_auc"].append(vm["roc_auc"])
        history["val_vid_auc"].append(v_auc)

        dt = time.perf_counter() - t0
        marker = ""
        if v_auc > best_score:
            best_score = v_auc
            torch.save(
                {
                    "arch": "efficientnet_b0",
                    "image_size": IMAGE_SIZE,
                    "in_channels": 3,
                    "dropout": DROPOUT,
                    "dataset": f"FaceForensics++ c23 ({n_v * 2} videos, v2 regularized)",
                    "state_dict": model.state_dict(),
                },
                ckpt_path,
            )
            marker = "  <-- BEST SAVED"
        print(
            f"Epoch {epoch:02d}/{EPOCHS:02d} | tr={tr_loss:.4f} | val={val_loss:.4f} | "
            f"f_acc={vm['accuracy']:.4f} | f_auc={vm['roc_auc']:.4f} | vid_auc={v_auc:.4f} | {dt:.1f}s{marker}",
            flush=True,
        )

    best = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(best["state_dict"])
    model.eval()
    tp_list, ty_list, tv_list = [], [], []
    t_inf = time.perf_counter()
    with torch.no_grad():
        for x, y, vids in te_loader:
            x = x.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                probs = torch.sigmoid(model(x))
            tp_list.append(probs.float().cpu().numpy())
            ty_list.append(y.numpy())
            tv_list.extend(list(vids))
    if device.type == "cuda":
        torch.cuda.synchronize()
    total_ms = (time.perf_counter() - t_inf) * 1000.0
    tp, ty = np.concatenate(tp_list), np.concatenate(ty_list)
    frame_metrics = compute_metrics(ty, tp)
    vy_te, vp_te = video_level_aggregate(tv_list, ty, tp)
    video_metrics = compute_metrics(vy_te, vp_te)
    latency_ms = round(total_ms / max(len(ty), 1), 3)

    summary = {
        "model": "FaceForensicsEfficientNet v2 (EfficientNet-B0, 224x224 RGB, regularized)",
        "dataset_source": f"FaceForensics++ c23 (xdxd003/ff-c23, {n_v * 2} videos)",
        "device": str(device),
        "seed": SEED,
        "params": sum(p.numel() for p in model.parameters()),
        "splits": {"train_frames": len(tr_items), "val_frames": len(val_items), "test_frames": len(te_items), "test_videos": len(vy_te)},
        "latency_ms_per_frame": latency_ms,
        "frame_level_test_metrics": frame_metrics,
        "video_level_test_metrics": video_metrics,
        "history": history,
    }
    (WORK_DIR / "evaluation_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    save_report_plot(history, video_metrics["confusion_matrix"], WORK_DIR / "training_curves_and_cm.png", "Video-Level")

    print("\n================ FINAL FRAME-LEVEL TEST METRICS ================", flush=True)
    print(json.dumps(frame_metrics, indent=2), flush=True)
    print("\n================ FINAL VIDEO-LEVEL TEST METRICS ================", flush=True)
    print(json.dumps(video_metrics, indent=2), flush=True)
    print(f"Latency: {latency_ms} ms/frame on {device}", flush=True)


if __name__ == "__main__":
    main()