"""Skrip Pelatihan MobileNetV2 + Evaluasi Lengkap & Ensemble (KopiScan).

Menggunakan kembali bobot CNN Custom yang sudah dilatih di
`models/cnn_custom_kopiscan.pth` tanpa mengulang training CNN Custom.
Menjaga split Train/Val/Test identik dengan `train.py` (SEED=42).

Menjalankan:
    python train_mobilenetv2.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.utils.class_weight import compute_class_weight
import torch
import torch.nn as nn

import train as T
from src.models import CustomCNN, build_mobilenetv2

# Konfigurasi MobileNetV2 (Two-Stage Transfer Learning)
EPOCHS_MNET_STAGE1 = 10
EPOCHS_MNET_STAGE2 = 12
PATIENCE_MNET = 4


def main() -> None:
    t_start = time.time()
    T.set_seed(T.SEED)
    T.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    T.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    cnn_ckpt = T.MODELS_DIR / "cnn_custom_kopiscan.pth"
    if not cnn_ckpt.is_file():
        raise FileNotFoundError(
            f"Bobot CNN Custom tidak ditemukan di {cnn_ckpt}. Jalankan `python train.py` terlebih dahulu."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pin_mem = device.type == "cuda"
    print(f"Device      : {device}", flush=True)
    if device.type == "cuda":
        print(f"GPU         : {torch.cuda.get_device_name(0)}", flush=True)

    dataset_dir = next((p for p in T.DATASET_CANDIDATES if (p / "train").is_dir()), None)
    if dataset_dir is None:
        raise FileNotFoundError(
            "Folder KopiScan_Dataset/train tidak ditemukan. Pastikan sejajar dengan KopiScan_UAP."
        )

    train_dir = dataset_dir / "train"
    test_dir = dataset_dir / "test"
    class_names = sorted([d.name for d in train_dir.iterdir() if d.is_dir()])
    num_classes = len(class_names)

    # Split IDENTIK dengan train.py (SEED=42) agar val set bebas leakage dari CNN Custom
    train_all = T.scan_split_samples(train_dir, class_names)
    test_samples = T.scan_split_samples(test_dir, class_names)
    all_train_labels = np.array([y for _, y in train_all])
    test_labels = np.array([y for _, y in test_samples])

    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=T.SEED)
    tr_idx, va_idx = next(sss.split(np.zeros(len(train_all)), all_train_labels))
    train_samples = [train_all[i] for i in tr_idx]
    val_samples = [train_all[i] for i in va_idx]
    train_labels = np.array([y for _, y in train_samples])
    val_labels = np.array([y for _, y in val_samples])

    print(f"Dataset Dir : {dataset_dir}", flush=True)
    print(f"Kelas ({num_classes})   : {class_names}", flush=True)
    print(f"Split       : Train={len(train_samples)} | Val={len(val_samples)} | Test={len(test_samples)}", flush=True)

    cw = compute_class_weight("balanced", classes=np.arange(num_classes), y=train_labels)
    cw_tensor = torch.tensor(cw, dtype=torch.float32, device=device)
    print("Class Weights:", {class_names[i]: round(float(cw[i]), 3) for i in range(num_classes)}, flush=True)
    criterion = nn.CrossEntropyLoss(weight=cw_tensor, label_smoothing=0.05)

    # ------------------------------------------------------------------
    # MODEL 2: MobileNetV2 (Two-Stage Transfer Learning, ImageNet norm)
    # ------------------------------------------------------------------
    tr_mnet, va_mnet, te_mnet = T.make_loaders(
        train_samples, val_samples, test_samples, normalize_imagenet=True, pin_memory=pin_mem
    )
    mnet_model = build_mobilenetv2(num_classes=num_classes, pretrained=True).to(device)

    # Stage 1: Feature Extraction (backbone frozen)
    for p in mnet_model.features.parameters():
        p.requires_grad = False
    mnet_opt_s1 = torch.optim.AdamW(
        mnet_model.classifier.parameters(), lr=1e-3, weight_decay=1e-4
    )
    hist_s1, state_s1, loss_s1 = T.train_phase(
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
    print(f"Trainable params saat Stage 2 Fine-Tuning: {sum(p.numel() for p in trainable_params):,}", flush=True)
    mnet_opt_s2 = torch.optim.AdamW(trainable_params, lr=5e-5, weight_decay=1e-4)
    hist_s2, state_s2, loss_s2 = T.train_phase(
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
    mnet_ckpt = T.MODELS_DIR / "mobilenetv2_kopiscan.pth"
    torch.save(best_mnet_state, mnet_ckpt)
    T.plot_training_curves(
        [hist_s1, hist_s2],
        "MobileNetV2 (Stage 1 + Fine-Tuning)",
        T.RESULTS_DIR / "training_curves_mobilenetv2.png",
    )
    print(f"\nSaved {mnet_ckpt.name} — dipilih {chosen}", flush=True)

    # ------------------------------------------------------------------
    # Muat kembali CNN Custom + Optimasi Bobot Ensemble di Validation Set
    # ------------------------------------------------------------------
    _, va_cnn, te_cnn = T.make_loaders(
        train_samples, val_samples, test_samples, normalize_imagenet=False, pin_memory=pin_mem
    )
    cnn_model = CustomCNN(num_classes=num_classes)
    cnn_model.load_state_dict(torch.load(cnn_ckpt, map_location=device, weights_only=True))
    cnn_model.to(device).eval()

    val_proba_cnn = T.predict_proba(cnn_model, va_cnn, device)
    val_proba_mnet = T.predict_proba(mnet_model, va_mnet, device)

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

    # Evaluasi akhir pada Test Set murni (1.139 gambar unik)
    test_proba_cnn = T.predict_proba(cnn_model, te_cnn, device)
    test_proba_mnet = T.predict_proba(mnet_model, te_mnet, device)
    test_proba_ens = best_w_cnn * test_proba_cnn + best_w_mnet * test_proba_mnet

    res_cnn = T.evaluate_and_save(
        "CNN Custom", test_labels, test_proba_cnn, class_names, "cnn", T.count_params(cnn_model)
    )
    res_mnet = T.evaluate_and_save(
        "MobileNetV2",
        test_labels,
        test_proba_mnet,
        class_names,
        "mobilenetv2",
        T.count_params(mnet_model),
    )
    res_ens = T.evaluate_and_save(
        f"Ensemble ({best_w_cnn:.2f} CNN + {best_w_mnet:.2f} MobileNetV2)",
        test_labels,
        test_proba_ens,
        class_names,
        "ensemble",
        T.count_params(cnn_model) + T.count_params(mnet_model),
    )

    T.save_error_analysis(
        test_samples,
        test_labels,
        test_proba_mnet,
        class_names,
        T.RESULTS_DIR / "error_analysis_mobilenetv2.png",
    )

    comp_df = pd.DataFrame([res_cnn, res_mnet, res_ens])
    comp_df.to_csv(T.RESULTS_DIR / "model_comparison.csv", index=False)

    payload = {
        "framework": "PyTorch",
        "device_trained": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "seed": T.SEED,
        "image_size": [T.IMG_SIZE, T.IMG_SIZE],
        "train_samples": len(train_samples),
        "val_samples": len(val_samples),
        "test_samples": len(test_samples),
        "class_names": class_names,
        "ensemble_weights": {"cnn_custom": best_w_cnn, "mobilenetv2": best_w_mnet},
        "models": [res_cnn, res_mnet, res_ens],
        "elapsed_seconds_mobilenetv2": round(time.time() - t_start, 1),
    }
    with open(T.RESULTS_DIR / "model_comparison.json", "w", encoding="utf-8") as fp:
        json.dump(payload, fp, indent=2)
    joblib.dump(payload, T.MODELS_DIR / "kopiscan_metadata.joblib")

    # Plot perbandingan metrik antar model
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
    plt.savefig(T.RESULTS_DIR / "metrics_comparison.png", dpi=150)
    plt.close(fig)

    print(f"\nSELESAI dalam {(time.time() - t_start) / 60:.1f} menit!", flush=True)
    print(f"File model di  : {sorted(p.name for p in T.MODELS_DIR.iterdir())}", flush=True)
    print(f"File hasil di  : {sorted(p.name for p in T.RESULTS_DIR.iterdir())}", flush=True)


if __name__ == "__main__":
    main()
