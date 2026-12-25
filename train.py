"""Skrip Pelatihan & Evaluasi KopiScan (PyTorch CUDA / CPU).

Melatih dan mengevaluasi dua arsitektur Deep Learning:
  1. Custom CNN (training from scratch)
  2. MobileNetV2 (two-stage transfer learning: feature extraction -> fine-tuning)
  + Bonus: Ensemble Soft Voting (bobot dioptimalkan pada validation set)

Menjalankan:
    python train.py
"""

from __future__ import annotations

import copy
import json
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")  # Aman untuk eksekusi headless / terminal
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.utils.class_weight import compute_class_weight
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.models import CustomCNN, build_mobilenetv2

# ---------------------------------------------------------------------------
# Konfigurasi Utama & Reproduksibilitas
# ---------------------------------------------------------------------------
SEED = 42
IMG_SIZE = 224
BATCH_SIZE = 32
NUM_WORKERS = 0  # Stabil di Windows tanpa overhead multiprocessing

EPOCHS_CNN = 30
EPOCHS_MNET_STAGE1 = 10
EPOCHS_MNET_STAGE2 = 15

PATIENCE_CNN = 7
PATIENCE_MNET = 5

ROOT_DIR = Path(__file__).resolve().parent
MODELS_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "results"
DATASET_CANDIDATES = [
    ROOT_DIR.parent / "KopiScan_Dataset",
    ROOT_DIR / "KopiScan_Dataset",
    Path(r"d:\z Rafian\tugas kuliah\pembelajaran mesin\KopiScan_Dataset"),
]

VALID_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

RAW_COUNTS_REF = {
    "Cerscospora": 7681,
    "Healthy": 19483,
    "Leaf_Rust": 8836,
    "Miner": 17478,
    "Phoma": 7057,
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


class PathImageDataset(Dataset):
    """Dataset ringan dari daftar (path_gambar, label_int)."""

    def __init__(self, samples: List[Tuple[Path, int]], transform=None) -> None:
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path, label = self.samples[idx]
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
        if self.transform is not None:
            rgb = self.transform(rgb)
        return rgb, label


def scan_split_samples(split_dir: Path, class_names: List[str]) -> List[Tuple[Path, int]]:
    samples: List[Tuple[Path, int]] = []
    for cls_idx, cls_name in enumerate(class_names):
        cls_dir = split_dir / cls_name
        if not cls_dir.is_dir():
            continue
        for p in sorted(cls_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in VALID_EXTS:
                samples.append((p, cls_idx))
    return samples


def build_transforms(normalize_imagenet: bool):
    """Augmentasi khusus data training; evaluasi hanya resize + normalisasi."""
    norm = (
        [transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)]
        if normalize_imagenet
        else []
    )
    train_tf = transforms.Compose(
        [
            transforms.RandomResizedCrop(IMG_SIZE, scale=(0.80, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.3),
            transforms.RandomRotation(degrees=20),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.03),
            transforms.ToTensor(),
            *norm,
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            *norm,
        ]
    )
    return train_tf, eval_tf


def make_loaders(
    train_samples: List[Tuple[Path, int]],
    val_samples: List[Tuple[Path, int]],
    test_samples: List[Tuple[Path, int]],
    normalize_imagenet: bool,
    pin_memory: bool,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    train_tf, eval_tf = build_transforms(normalize_imagenet)
    train_loader = DataLoader(
        PathImageDataset(train_samples, train_tf),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        PathImageDataset(val_samples, eval_tf),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        PathImageDataset(test_samples, eval_tf),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader, test_loader


def freeze_bn_eval(module: nn.Module) -> None:
    """Menjaga statistik running mean/var BatchNorm tetap beku saat fine-tuning."""
    for m in module.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.eval()


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    keep_backbone_bn_eval: bool = False,
) -> Tuple[float, float]:
    is_train = optimizer is not None
    model.train(is_train)
    if is_train and keep_backbone_bn_eval and hasattr(model, "features"):
        freeze_bn_eval(model.features)

    running_loss = 0.0
    correct = 0
    total = 0

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            logits = model(images)
            loss = criterion(logits, labels)

            if is_train:
                loss.backward()
                optimizer.step()

            bs = labels.size(0)
            running_loss += loss.item() * bs
            preds = torch.argmax(logits, dim=1)
            correct += (preds == labels).sum().item()
            total += bs

    return running_loss / max(1, total), correct / max(1, total)


def train_phase(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epochs: int,
    patience: int,
    phase_name: str,
    keep_backbone_bn_eval: bool = False,
) -> Tuple[Dict[str, List[float]], Dict[str, torch.Tensor], float]:
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.3, patience=2, min_lr=1e-7
    )
    history: Dict[str, List[float]] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }
    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0

    print(f"\n=== {phase_name} ({epochs} epoch maks, patience={patience}) ===", flush=True)
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = run_epoch(
            model, train_loader, criterion, device, optimizer, keep_backbone_bn_eval
        )
        va_loss, va_acc = run_epoch(model, val_loader, criterion, device)
        scheduler.step(va_loss)
        lr_now = optimizer.param_groups[0]["lr"]

        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["val_loss"].append(va_loss)
        history["val_acc"].append(va_acc)

        tag = ""
        if va_loss < best_val_loss - 1e-4:
            best_val_loss = va_loss
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
            tag = " *"
        else:
            no_improve += 1

        dt = time.time() - t0
        print(
            f"  Epoch {epoch:02d}/{epochs:02d} | {dt:5.1f}s | lr={lr_now:.1e} | "
            f"tr_loss={tr_loss:.4f} tr_acc={tr_acc:.4f} | "
            f"va_loss={va_loss:.4f} va_acc={va_acc:.4f}{tag}",
            flush=True,
        )

        if no_improve >= patience:
            print(f"  EarlyStopping aktif pada epoch {epoch} (best va_loss={best_val_loss:.4f}).", flush=True)
            break

    model.load_state_dict(best_state)
    return history, best_state, best_val_loss


@torch.no_grad()
def predict_proba(model: nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    probs_list: List[np.ndarray] = []
    for images, _ in loader:
        images = images.to(device, non_blocking=True)
        logits = model(images)
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        probs_list.append(probs)
    return np.concatenate(probs_list, axis=0)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def plot_training_curves(
    histories: List[Dict[str, List[float]]], title: str, save_path: Path
) -> None:
    tr_acc, va_acc, tr_loss, va_loss = [], [], [], []
    split_points = []
    for h in histories:
        tr_acc.extend(h["train_acc"])
        va_acc.extend(h["val_acc"])
        tr_loss.extend(h["train_loss"])
        va_loss.extend(h["val_loss"])
        split_points.append(len(tr_acc))

    epochs_range = range(1, len(tr_acc) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    ax1.plot(epochs_range, tr_acc, label="Train Accuracy", color="#1B4332", linewidth=2)
    ax1.plot(epochs_range, va_acc, label="Val Accuracy", color="#D97706", linewidth=2)
    ax1.set_title(f"{title} — Accuracy")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.grid(True, linestyle="--", alpha=0.35)

    ax2.plot(epochs_range, tr_loss, label="Train Loss", color="#1B4332", linewidth=2)
    ax2.plot(epochs_range, va_loss, label="Val Loss", color="#D97706", linewidth=2)
    ax2.set_title(f"{title} — Loss")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.grid(True, linestyle="--", alpha=0.35)

    if len(split_points) > 1:
        for sp in split_points[:-1]:
            ax1.axvline(sp + 0.5, color="#6B7280", linestyle=":", label="Mulai Fine-Tuning")
            ax2.axvline(sp + 0.5, color="#6B7280", linestyle=":", label="Mulai Fine-Tuning")

    ax1.legend()
    ax2.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def evaluate_and_save(
    model_label: str,
    y_true: np.ndarray,
    y_proba: np.ndarray,
    class_names: List[str],
    save_slug: str,
    param_count: int,
) -> dict:
    y_pred = np.argmax(y_proba, axis=1)
    acc = accuracy_score(y_true, y_pred)
    m_prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
    m_rec = recall_score(y_true, y_pred, average="macro", zero_division=0)
    m_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    w_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    print(f"\n=== EVALUASI TEST SET: {model_label} ===")
    print(f"Accuracy         : {acc:.4f} ({acc * 100:.2f}%)")
    print(f"Macro Precision  : {m_prec:.4f}")
    print(f"Macro Recall     : {m_rec:.4f}")
    print(f"Macro F1-Score   : {m_f1:.4f}")
    print(f"Weighted F1-Score: {w_f1:.4f}")
    print(classification_report(y_true, y_pred, target_names=class_names, digits=4, zero_division=0))

    rep_dict = classification_report(
        y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0
    )
    pd.DataFrame(rep_dict).T.round(4).to_csv(RESULTS_DIR / f"classification_report_{save_slug}.csv")

    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(cm, interpolation="nearest", cmap="Greens")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    n_cls = len(class_names)
    ax.set(
        xticks=np.arange(n_cls),
        yticks=np.arange(n_cls),
        xticklabels=class_names,
        yticklabels=class_names,
        title=f"Confusion Matrix — {model_label}",
        ylabel="Label Aktual",
        xlabel="Label Prediksi",
    )
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", rotation_mode="anchor")
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontweight="bold",
            )
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / f"confusion_matrix_{save_slug}.png", dpi=150)
    plt.close(fig)

    return {
        "model": model_label,
        "accuracy": round(float(acc), 6),
        "macro_precision": round(float(m_prec), 6),
        "macro_recall": round(float(m_rec), 6),
        "macro_f1": round(float(m_f1), 6),
        "weighted_f1": round(float(w_f1), 6),
        "params": int(param_count),
    }


def save_eda_artifacts(
    train_all: List[Tuple[Path, int]],
    test_all: List[Tuple[Path, int]],
    class_names: List[str],
) -> None:
    tr_counts = {c: 0 for c in class_names}
    te_counts = {c: 0 for c in class_names}
    for _, y in train_all:
        tr_counts[class_names[y]] += 1
    for _, y in test_all:
        te_counts[class_names[y]] += 1

    classes_rows = []
    for c in class_names:
        classes_rows.append(
            {
                "Kelas": c,
                "File Mentah": RAW_COUNTS_REF.get(c, tr_counts[c] + te_counts[c]),
                "Unik": tr_counts[c] + te_counts[c],
                "Train": tr_counts[c],
                "Test": te_counts[c],
            }
        )

    dataset_summary = {
        "raw_total": sum(RAW_COUNTS_REF.values()),
        "total_unique": len(train_all) + len(test_all),
        "total_train": len(train_all),
        "total_test": len(test_all),
        "classes": classes_rows,
    }
    with open(RESULTS_DIR / "dataset_summary.json", "w", encoding="utf-8") as fp:
        json.dump(dataset_summary, fp, indent=2)

    # Distribusi kelas
    df = pd.DataFrame(classes_rows)
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(class_names))
    w = 0.36
    ax.bar(x - w / 2, df["Train"], w, label="Train (80%)", color="#1B4332")
    ax.bar(x + w / 2, df["Test"], w, label="Test (20%)", color="#D97706")
    ax.set_xticks(x)
    ax.set_xticklabels(df["Kelas"])
    ax.set_ylabel("Jumlah Gambar")
    ax.set_title("Distribusi Kelas Dataset KopiScan (Bebas Duplikat MD5)")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "class_distribution.png", dpi=150)
    plt.close(fig)

    # Sampel gambar per kelas
    n_cls = len(class_names)
    fig, axes = plt.subplots(n_cls, 3, figsize=(8.5, 2.2 * n_cls))
    for r, c in enumerate(class_names):
        c_paths = [p for p, y in train_all if class_names[y] == c][:3]
        for col, p in enumerate(c_paths):
            ax = axes[r, col]
            with Image.open(p) as im:
                ax.imshow(im.convert("RGB"))
            ax.axis("off")
            if col == 1:
                ax.set_title(f"{c} ({tr_counts[c]} train)", fontsize=9.5, fontweight="bold")
    plt.suptitle("Sampel Gambar per Kelas (Data Train)", fontsize=12, y=1.01)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "sample_images.png", dpi=120, bbox_inches="tight")
    plt.close(fig)


def save_error_analysis(
    test_samples: List[Tuple[Path, int]],
    y_true: np.ndarray,
    y_proba: np.ndarray,
    class_names: List[str],
    save_path: Path,
) -> None:
    y_pred = np.argmax(y_proba, axis=1)
    wrong_idx = np.where(y_pred != y_true)[0]
    print(f"Total salah prediksi MobileNetV2: {len(wrong_idx)} / {len(y_true)}")
    if len(wrong_idx) == 0:
        return
    chosen = wrong_idx[:9]
    cols = 3
    rows = int(np.ceil(len(chosen) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(10, 3.2 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, idx in zip(axes, chosen):
        img_path, _ = test_samples[idx]
        with Image.open(img_path) as im:
            ax.imshow(im.convert("RGB"))
        actual = class_names[y_true[idx]]
        pred = class_names[y_pred[idx]]
        conf = y_proba[idx, y_pred[idx]] * 100.0
        ax.set_title(f"Asli: {actual}\nPred: {pred} ({conf:.1f}%)", fontsize=9, color="#B91C1C")
    plt.suptitle("Contoh Kesalahan Prediksi — MobileNetV2", fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=130)
    plt.close(fig)


def main() -> None:
    t_start = time.time()
    set_seed(SEED)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pin_mem = device.type == "cuda"
    print(f"Device      : {device}", flush=True)
    if device.type == "cuda":
        print(f"GPU         : {torch.cuda.get_device_name(0)}", flush=True)

    dataset_dir = next((p for p in DATASET_CANDIDATES if (p / "train").is_dir()), None)
    if dataset_dir is None:
        raise FileNotFoundError(
            "Folder KopiScan_Dataset/train tidak ditemukan. Pastikan sejajar dengan KopiScan_UAP."
        )
    train_dir = dataset_dir / "train"
    test_dir = dataset_dir / "test"
    class_names = sorted([d.name for d in train_dir.iterdir() if d.is_dir()])
    num_classes = len(class_names)

    train_all = scan_split_samples(train_dir, class_names)
    test_samples = scan_split_samples(test_dir, class_names)
    all_train_labels = np.array([y for _, y in train_all])
    test_labels = np.array([y for _, y in test_samples])

    # Stratified 80/20 split dari train/ -> train & val (test/ tetap murni)
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
    tr_idx, va_idx = next(sss.split(np.zeros(len(train_all)), all_train_labels))
    train_samples = [train_all[i] for i in tr_idx]
    val_samples = [train_all[i] for i in va_idx]
    train_labels = np.array([y for _, y in train_samples])
    val_labels = np.array([y for _, y in val_samples])

    print(f"Dataset Dir : {dataset_dir}", flush=True)
    print(f"Kelas ({num_classes})   : {class_names}", flush=True)
    print(f"Split       : Train={len(train_samples)} | Val={len(val_samples)} | Test={len(test_samples)}", flush=True)

    # Simpan daftar kelas & EDA
    with open(MODELS_DIR / "class_names.json", "w", encoding="utf-8") as fp:
        json.dump(class_names, fp, indent=2)
    save_eda_artifacts(train_all, test_samples, class_names)

    # Class weights untuk mengatasi ketidakseimbangan kelas
    cw = compute_class_weight("balanced", classes=np.arange(num_classes), y=train_labels)
    cw_tensor = torch.tensor(cw, dtype=torch.float32, device=device)
    print("Class Weights:", {class_names[i]: round(float(cw[i]), 3) for i in range(num_classes)}, flush=True)
    criterion = nn.CrossEntropyLoss(weight=cw_tensor, label_smoothing=0.05)

    # ------------------------------------------------------------------
    # MODEL 1: Custom CNN (normalisasi [0, 1])
    # ------------------------------------------------------------------
    tr_cnn, va_cnn, te_cnn = make_loaders(
        train_samples, val_samples, test_samples, normalize_imagenet=False, pin_memory=pin_mem
    )
    cnn_model = CustomCNN(num_classes=num_classes).to(device)
    cnn_opt = torch.optim.AdamW(cnn_model.parameters(), lr=1e-3, weight_decay=1e-4)
    hist_cnn, cnn_state, cnn_best_loss = train_phase(
        cnn_model,
        tr_cnn,
        va_cnn,
        criterion,
        cnn_opt,
        device,
        epochs=EPOCHS_CNN,
        patience=PATIENCE_CNN,
        phase_name="MODEL 1: CNN Custom (From Scratch)",
    )
    torch.save(cnn_state, MODELS_DIR / "cnn_custom_kopiscan.pth")
    plot_training_curves([hist_cnn], "CNN Custom", RESULTS_DIR / "training_curves_cnn.png")
    print(f"Saved CNN Custom (best val_loss={cnn_best_loss:.4f})", flush=True)

    # ------------------------------------------------------------------
    # MODEL 2: MobileNetV2 (Two-Stage Transfer Learning, ImageNet norm)
    # ------------------------------------------------------------------
    tr_mnet, va_mnet, te_mnet = make_loaders(
        train_samples, val_samples, test_samples, normalize_imagenet=True, pin_memory=pin_mem
    )
    mnet_model = build_mobilenetv2(num_classes=num_classes, pretrained=True).to(device)

    # Stage 1: Feature Extraction (backbone frozen)
    for p in mnet_model.features.parameters():
        p.requires_grad = False
    mnet_opt_s1 = torch.optim.AdamW(
        mnet_model.classifier.parameters(), lr=1e-3, weight_decay=1e-4
    )
    hist_s1, state_s1, loss_s1 = train_phase(
        mnet_model,
        tr_mnet,
        va_mnet,
        criterion,
        mnet_opt_s1,
        device,
        epochs=EPOCHS_MNET_STAGE1,
        patience=PATIENCE_MNET,
        phase_name="MODEL 2 (Stage 1): MobileNetV2 Feature Extraction",
        keep_backbone_bn_eval=True,
    )

    # Stage 2: Fine-Tuning 5 blok terakhir (BatchNorm tetap frozen)
    for idx, block in enumerate(mnet_model.features):
        unfreeze = idx >= 14
        for p in block.parameters():
            p.requires_grad = unfreeze
    for m in mnet_model.features.modules():
        if isinstance(m, nn.BatchNorm2d):
            for p in m.parameters():
                p.requires_grad = False

    trainable_params = [p for p in mnet_model.parameters() if p.requires_grad]
    mnet_opt_s2 = torch.optim.AdamW(trainable_params, lr=5e-5, weight_decay=1e-4)
    hist_s2, state_s2, loss_s2 = train_phase(
        mnet_model,
        tr_mnet,
        va_mnet,
        criterion,
        mnet_opt_s2,
        device,
        epochs=EPOCHS_MNET_STAGE2,
        patience=PATIENCE_MNET,
        phase_name="MODEL 2 (Stage 2): MobileNetV2 Fine-Tuning",
        keep_backbone_bn_eval=True,
    )

    if loss_s2 <= loss_s1:
        best_mnet_state = state_s2
        chosen = f"Stage 2 (va_loss={loss_s2:.4f} <= Stage 1 {loss_s1:.4f})"
    else:
        best_mnet_state = state_s1
        chosen = f"Stage 1 (va_loss={loss_s1:.4f} < Stage 2 {loss_s2:.4f})"
    mnet_model.load_state_dict(best_mnet_state)
    torch.save(best_mnet_state, MODELS_DIR / "mobilenetv2_kopiscan.pth")
    plot_training_curves(
        [hist_s1, hist_s2],
        "MobileNetV2 (Stage 1 + Fine-Tuning)",
        RESULTS_DIR / "training_curves_mobilenetv2.png",
    )
    print(f"Saved MobileNetV2 — dipilih {chosen}", flush=True)

    # ------------------------------------------------------------------
    # Optimasi Bobot Ensemble di Validation Set & Evaluasi Akhir di Test
    # ------------------------------------------------------------------
    val_proba_cnn = predict_proba(cnn_model, va_cnn, device)
    val_proba_mnet = predict_proba(mnet_model, va_mnet, device)

    best_w_mnet, best_val_f1 = 0.5, -1.0
    for w in np.linspace(0.0, 1.0, 21):
        blend = w * val_proba_mnet + (1.0 - w) * val_proba_cnn
        score = f1_score(val_labels, np.argmax(blend, axis=1), average="macro", zero_division=0)
        if score > best_val_f1:
            best_val_f1 = float(score)
            best_w_mnet = float(round(w, 2))
    best_w_cnn = float(round(1.0 - best_w_mnet, 2))
    print(
        f"\nBobot optimal ensemble (dari val): CNN={best_w_cnn:.2f}, "
        f"MobileNetV2={best_w_mnet:.2f} (val macro-F1={best_val_f1:.4f})",
        flush=True,
    )

    test_proba_cnn = predict_proba(cnn_model, te_cnn, device)
    test_proba_mnet = predict_proba(mnet_model, te_mnet, device)
    test_proba_ens = best_w_cnn * test_proba_cnn + best_w_mnet * test_proba_mnet

    res_cnn = evaluate_and_save(
        "CNN Custom", test_labels, test_proba_cnn, class_names, "cnn", count_params(cnn_model)
    )
    res_mnet = evaluate_and_save(
        "MobileNetV2",
        test_labels,
        test_proba_mnet,
        class_names,
        "mobilenetv2",
        count_params(mnet_model),
    )
    res_ens = evaluate_and_save(
        f"Ensemble ({best_w_cnn:.2f} CNN + {best_w_mnet:.2f} MobileNetV2)",
        test_labels,
        test_proba_ens,
        class_names,
        "ensemble",
        count_params(cnn_model) + count_params(mnet_model),
    )

    save_error_analysis(
        test_samples,
        test_labels,
        test_proba_mnet,
        class_names,
        RESULTS_DIR / "error_analysis_mobilenetv2.png",
    )

    comp_df = pd.DataFrame([res_cnn, res_mnet, res_ens])
    comp_df.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)

    payload = {
        "framework": "PyTorch",
        "device_trained": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "seed": SEED,
        "image_size": [IMG_SIZE, IMG_SIZE],
        "train_samples": len(train_samples),
        "val_samples": len(val_samples),
        "test_samples": len(test_samples),
        "class_names": class_names,
        "ensemble_weights": {"cnn_custom": best_w_cnn, "mobilenetv2": best_w_mnet},
        "models": [res_cnn, res_mnet, res_ens],
        "elapsed_seconds": round(time.time() - t_start, 1),
    }
    with open(RESULTS_DIR / "model_comparison.json", "w", encoding="utf-8") as fp:
        json.dump(payload, fp, indent=2)
    joblib.dump(payload, MODELS_DIR / "kopiscan_metadata.joblib")

    # Plot perbandingan metrik
    metrics_cols = ["accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"]
    labels_short = ["Accuracy", "Macro Prec", "Macro Rec", "Macro F1", "Weighted F1"]
    x = np.arange(len(metrics_cols))
    width = 0.25

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    colors = ["#6F4E37", "#2D6A4F", "#D97706"]
    names_short = ["CNN Custom", "MobileNetV2", "Ensemble"]
    for i, (row, clr, nm) in enumerate(zip([res_cnn, res_mnet, res_ens], colors, names_short)):
        vals = [row[m] * 100.0 for m in metrics_cols]
        bars = ax.bar(x + (i - 1) * width, vals, width, label=nm, color=clr)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.6, f"{v:.1f}", ha="center", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_short)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Skor (%)")
    ax.set_title("Perbandingan Kinerja Model pada Data Test (KopiScan)")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "metrics_comparison.png", dpi=150)
    plt.close(fig)

    print(f"\nSELESAI dalam {(time.time() - t_start) / 60:.1f} menit!", flush=True)
    print(f"Model tersimpan di  : {MODELS_DIR}", flush=True)
    print(f"Hasil tersimpan di  : {RESULTS_DIR}", flush=True)


if __name__ == "__main__":
    main()
