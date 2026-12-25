"""Antarmuka Web Streamlit untuk KopiScan: Klasifikasi Penyakit Daun Kopi (PyTorch)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st

from src.disease_info import CLASS_ORDER, DISEASE_INFO, format_class_label

# ---------------------------------------------------------------------------
# Konfigurasi Halaman & Tema Kustom
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="KopiScan — Klasifikasi Penyakit Daun Kopi",
    page_icon="☕",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .stApp { background-color: #FAF7F2; }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1B4332 0%, #244F3C 100%);
    }
    [data-testid="stSidebar"] * { color: #F4F1EA !important; }
    .hero-card {
        background: linear-gradient(135deg, #1B4332 0%, #2D6A4F 55%, #6F4E37 100%);
        color: #FFFFFF;
        padding: 1.8rem 2rem;
        border-radius: 16px;
        margin-bottom: 1.25rem;
        box-shadow: 0 8px 24px rgba(27, 67, 50, 0.14);
    }
    .hero-card h1 { color: #FFFFFF; margin: 0 0 0.4rem 0; font-size: 2rem; }
    .hero-card p { color: #EFEAE1; margin: 0; font-size: 1rem; }
    .result-card {
        background-color: #FFFFFF;
        border-radius: 14px;
        padding: 1.25rem 1.4rem;
        border-left: 6px solid #2D6A4F;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.06);
        margin-bottom: 1rem;
    }
    .kpi-box {
        background-color: #FFFFFF;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        border: 1px solid #E5DFD3;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.04);
        text-align: center;
    }
    .kpi-value { font-size: 1.7rem; font-weight: 700; color: #1B4332; margin: 0.15rem 0; }
    .kpi-label { font-size: 0.85rem; color: #6B7280; margin: 0; }
    .badge {
        display: inline-block;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        color: #FFFFFF;
        margin-left: 0.35rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Path Artefak
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent
MODELS_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "results"

CNN_MODEL_PATH = MODELS_DIR / "cnn_custom_kopiscan.pth"
MNET_MODEL_PATH = MODELS_DIR / "mobilenetv2_kopiscan.pth"
CLASS_NAMES_PATH = MODELS_DIR / "class_names.json"
COMPARISON_JSON_PATH = RESULTS_DIR / "model_comparison.json"
DATASET_SUMMARY_PATH = RESULTS_DIR / "dataset_summary.json"
IMG_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def load_class_names() -> List[str]:
    if CLASS_NAMES_PATH.is_file():
        with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as fp:
            data = json.load(fp)
            if isinstance(data, list) and data:
                return data
    return CLASS_ORDER


def load_json_safe(path: Path) -> Optional[dict]:
    if not path.is_file():
        return None
    try:
        with open(path, "r", encoding="utf-8") as fp:
            return json.load(fp)
    except Exception:
        return None


@st.cache_resource(show_spinner=False)
def load_torch_and_models(
    num_classes: int,
) -> Tuple[Optional[object], Optional[object], Dict[str, object], Optional[str]]:
    """Memuat PyTorch dan model `.pth` yang tersedia secara aman."""
    try:
        import torch  # type: ignore
        from torchvision import transforms  # type: ignore
        from src.models import CustomCNN, build_mobilenetv2
    except Exception as exc:  # pragma: no cover
        return None, None, {}, f"PyTorch belum terpasang atau gagal dimuat: {exc}"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaded: Dict[str, object] = {}
    errors: List[str] = []

    if CNN_MODEL_PATH.is_file():
        try:
            cnn = CustomCNN(num_classes=num_classes)
            state = torch.load(CNN_MODEL_PATH, map_location=device, weights_only=True)
            cnn.load_state_dict(state)
            cnn.to(device).eval()
            loaded["CNN Custom"] = cnn
        except Exception as exc:
            errors.append(f"Gagal memuat CNN Custom: {exc}")

    if MNET_MODEL_PATH.is_file():
        try:
            mnet = build_mobilenetv2(num_classes=num_classes, pretrained=False)
            state = torch.load(MNET_MODEL_PATH, map_location=device, weights_only=True)
            mnet.load_state_dict(state)
            mnet.to(device).eval()
            loaded["MobileNetV2"] = mnet
        except Exception as exc:
            errors.append(f"Gagal memuat MobileNetV2: {exc}")

    err_msg = " | ".join(errors) if errors else None
    return torch, transforms, loaded, err_msg


def make_tensor(image: Image.Image, model_key: str, torch_mod, tf_mod):
    """Menyiapkan tensor input (1, 3, 224, 224) sesuai normalisasi model."""
    steps = [tf_mod.Resize((IMG_SIZE, IMG_SIZE)), tf_mod.ToTensor()]
    if model_key == "MobileNetV2":
        steps.append(tf_mod.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD))
    pipe = tf_mod.Compose(steps)
    device = torch_mod.device("cuda" if torch_mod.cuda.is_available() else "cpu")
    return pipe(image.convert("RGB")).unsqueeze(0).to(device)


def predict_single(model_obj, model_key: str, image: Image.Image, torch_mod, tf_mod) -> np.ndarray:
    x = make_tensor(image, model_key, torch_mod, tf_mod)
    with torch_mod.no_grad():
        logits = model_obj(x)
        probs = torch_mod.softmax(logits, dim=1)[0].cpu().numpy()
    return np.asarray(probs, dtype=np.float32)


def make_gradcam_overlay(
    image: Image.Image,
    model_obj,
    model_key: str,
    class_idx: int,
    torch_mod,
    tf_mod,
) -> Optional[Image.Image]:
    """Menghasilkan overlay Grad-CAM untuk CNN Custom maupun MobileNetV2."""
    try:
        from src.models import get_target_conv_layer

        target_layer = get_target_conv_layer(model_obj, model_key)
        activations = []
        gradients = []

        def fwd_hook(_module, _inp, out):
            activations.append(out.detach())

        def bwd_hook(_module, _grad_in, grad_out):
            gradients.append(grad_out[0].detach())

        h1 = target_layer.register_forward_hook(fwd_hook)
        h2 = target_layer.register_full_backward_hook(bwd_hook)
        try:
            model_obj.zero_grad(set_to_none=True)
            x = make_tensor(image, model_key, torch_mod, tf_mod)
            logits = model_obj(x)
            score = logits[0, class_idx]
            score.backward()
        finally:
            h1.remove()
            h2.remove()

        if not activations or not gradients:
            return None

        act = activations[0][0]   # (C, H, W)
        grad = gradients[0][0]    # (C, H, W)
        weights = grad.mean(dim=(1, 2), keepdim=True)
        cam = (weights * act).sum(dim=0)
        cam = torch_mod.relu(cam)
        cam_np = cam.cpu().numpy()
        if cam_np.max() > 0:
            cam_np = cam_np / cam_np.max()

        base_rgb = image.convert("RGB")
        hm_img = Image.fromarray(np.uint8(255 * cam_np)).resize(base_rgb.size)
        hm_arr = np.asarray(hm_img, dtype=np.float32) / 255.0
        colored = (plt.get_cmap("jet")(hm_arr)[:, :, :3] * 255).astype(np.uint8)
        base_arr = np.asarray(base_rgb, dtype=np.float32)
        blended = np.clip(0.62 * base_arr + 0.38 * colored, 0, 255).astype(np.uint8)
        return Image.fromarray(blended)
    except Exception:
        return None


def render_probability_chart(probs: np.ndarray, class_names: List[str], title: str):
    order = np.argsort(probs)
    labels = [format_class_label(class_names[i]) for i in order]
    values = probs[order] * 100.0
    colors = ["#2D6A4F" if i == order[-1] else "#A7C4B5" for i in order]

    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    bars = ax.barh(labels, values, color=colors, edgecolor="none", height=0.6)
    ax.set_xlim(0, 108)
    ax.set_xlabel("Probabilitas (%)", fontsize=9, color="#374151")
    ax.set_title(title, fontsize=10.5, fontweight="bold", color="#1B4332", pad=10)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for bar, val in zip(bars, values):
        ax.text(
            val + 1.4,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}%",
            va="center",
            fontsize=8.5,
            color="#1F2937",
            fontweight="semibold",
        )
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def render_disease_card(class_name: str, confidence: float):
    info = DISEASE_INFO.get(
        class_name,
        {
            "display_name": class_name,
            "scientific_name": "-",
            "severity": "-",
            "badge_color": "#374151",
            "summary": "Informasi penyakit tidak tersedia.",
            "symptoms": [],
            "recommendations": [],
        },
    )
    st.markdown(
        f"""
        <div class="result-card" style="border-left-color: {info['badge_color']};">
            <div style="font-size:0.82rem; color:#6B7280; margin-bottom:0.2rem;">HASIL PREDIKSI</div>
            <div style="font-size:1.45rem; font-weight:700; color:#1B4332;">
                {info['display_name']}
                <span class="badge" style="background-color:{info['badge_color']};">
                    Tingkat: {info['severity']}
                </span>
            </div>
            <div style="font-style:italic; font-size:0.9rem; color:#6F4E37; margin:0.15rem 0 0.65rem 0;">
                {info['scientific_name']}
            </div>
            <div style="font-size:0.95rem; color:#1F2937; margin-bottom:0.5rem;">
                {info['summary']}
            </div>
            <div style="font-size:0.9rem; font-weight:600; color:#1B4332;">
                Confidence: {confidence * 100:.2f}%
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if confidence < 0.60:
        st.warning(
            "Tingkat keyakinan model di bawah 60%. Pastikan foto daun kopi jelas, "
            "fokus, pencahayaan cukup, dan menampilkan satu helai daun secara dekat."
        )
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Gejala Umum**")
        for s in info["symptoms"]:
            st.markdown(f"- {s}")
    with c2:
        st.markdown("**Rekomendasi Penanganan**")
        for r in info["recommendations"]:
            st.markdown(f"- {r}")


# ---------------------------------------------------------------------------
# Sidebar & Header
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## ☕ KopiScan")
    st.caption("Deteksi Penyakit Daun Kopi Berbasis Deep Learning")
    st.markdown("---")
    page = st.radio(
        "Menu Navigasi",
        [
            "🔍 Klasifikasi Daun",
            "📊 Perbandingan Model",
            "🌿 Tentang Dataset",
            "ℹ️ Tentang Proyek",
        ],
    )
    st.markdown("---")
    st.markdown("**Kelas Target (5 Kelas)**")
    for cls in CLASS_ORDER:
        st.markdown(f"- {DISEASE_INFO[cls]['display_name']}")
    st.markdown("---")
    st.caption("UAP Pembelajaran Mesin • Informatika UMM")

st.markdown(
    """
    <div class="hero-card">
        <h1>☕ KopiScan</h1>
        <p>
            Klasifikasi Penyakit Daun Kopi (<i>Healthy, Leaf Rust, Miner, Phoma, Cerscospora</i>)
            Menggunakan <b>Convolutional Neural Network (CNN)</b> dan <b>MobileNetV2</b>
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

class_names = load_class_names()

# ---------------------------------------------------------------------------
# HALAMAN 1: KLASIFIKASI DAUN
# ---------------------------------------------------------------------------
if page == "🔍 Klasifikasi Daun":
    torch_mod, tf_mod, models_dict, load_err = load_torch_and_models(len(class_names))
    if load_err:
        st.warning(load_err)

    if not models_dict:
        st.info(
            "Model terlatih belum ditemukan di folder `models/`. Jalankan **`python train.py`** "
            "terlebih dahulu untuk menghasilkan:\n"
            "- `models/cnn_custom_kopiscan.pth`\n"
            "- `models/mobilenetv2_kopiscan.pth`\n"
            "- `models/class_names.json`"
        )
    else:
        ctrl1, ctrl2 = st.columns([1.2, 1.8])
        with ctrl1:
            input_mode = st.radio("Sumber Gambar", ["Unggah File", "Kamera"], horizontal=True)
        with ctrl2:
            model_options = list(models_dict.keys())
            if len(models_dict) == 2:
                model_options.insert(0, "Ensemble (CNN + MobileNetV2)")
                model_options.append("Bandingkan Kedua Model")
            elif "MobileNetV2" in model_options:
                model_options.sort(key=lambda m: 0 if m == "MobileNetV2" else 1)
            selected_mode = st.selectbox("Pilih Model Inferensi", model_options)

        uploaded_img: Optional[Image.Image] = None
        if input_mode == "Unggah File":
            file_obj = st.file_uploader("Unggah foto daun kopi (JPG / JPEG / PNG)", type=["jpg", "jpeg", "png"])
            if file_obj is not None:
                uploaded_img = Image.open(file_obj)
        else:
            cam_obj = st.camera_input("Ambil foto daun kopi")
            if cam_obj is not None:
                uploaded_img = Image.open(cam_obj)

        show_gradcam = st.checkbox(
            "Tampilkan visualisasi Grad-CAM (area fokus model)",
            value=False,
            help="Menyoroti area daun yang paling memengaruhi keputusan model.",
        )

        if uploaded_img is not None:
            st.markdown("---")
            col_img, col_res = st.columns([1, 1.35], gap="large")
            with col_img:
                st.image(uploaded_img, caption="Gambar Input", use_container_width=True)
                st.caption(f"Resolusi asli: {uploaded_img.size[0]} × {uploaded_img.size[1]} piksel")

            gradcam_model_key = "MobileNetV2" if "MobileNetV2" in models_dict else list(models_dict.keys())[0]
            gradcam_class_idx = 0

            with col_res:
                with st.spinner("Menganalisis daun kopi..."):
                    if selected_mode == "Bandingkan Kedua Model":
                        probs_cnn = predict_single(models_dict["CNN Custom"], "CNN Custom", uploaded_img, torch_mod, tf_mod)
                        probs_mnet = predict_single(models_dict["MobileNetV2"], "MobileNetV2", uploaded_img, torch_mod, tf_mod)
                        idx_cnn = int(np.argmax(probs_cnn))
                        idx_mnet = int(np.argmax(probs_mnet))
                        gradcam_model_key, gradcam_class_idx = "MobileNetV2", idx_mnet

                        t1, t2 = st.columns(2)
                        with t1:
                            st.markdown("#### CNN Custom")
                            st.metric(format_class_label(class_names[idx_cnn]), f"{probs_cnn[idx_cnn] * 100:.2f}%")
                            render_probability_chart(probs_cnn, class_names, "Distribusi CNN Custom")
                        with t2:
                            st.markdown("#### MobileNetV2")
                            st.metric(format_class_label(class_names[idx_mnet]), f"{probs_mnet[idx_mnet] * 100:.2f}%")
                            render_probability_chart(probs_mnet, class_names, "Distribusi MobileNetV2")

                        if idx_cnn == idx_mnet:
                            st.success(f"Kedua model sepakat memprediksi **{format_class_label(class_names[idx_mnet])}**.")
                        else:
                            st.info("Kedua model memberikan prediksi berbeda. Cek menu **Perbandingan Model** untuk metrik F1 terbaik.")
                        render_disease_card(class_names[idx_mnet], float(probs_mnet[idx_mnet]))

                    elif selected_mode == "Ensemble (CNN + MobileNetV2)":
                        probs_cnn = predict_single(models_dict["CNN Custom"], "CNN Custom", uploaded_img, torch_mod, tf_mod)
                        probs_mnet = predict_single(models_dict["MobileNetV2"], "MobileNetV2", uploaded_img, torch_mod, tf_mod)
                        comp_meta = load_json_safe(COMPARISON_JSON_PATH) or {}
                        ens_w = comp_meta.get("ensemble_weights", {})
                        w_cnn = float(ens_w.get("cnn_custom", 0.35))
                        w_mnet = float(ens_w.get("mobilenetv2", 0.65))
                        probs_ens = w_cnn * probs_cnn + w_mnet * probs_mnet
                        top_idx = int(np.argmax(probs_ens))
                        gradcam_model_key, gradcam_class_idx = "MobileNetV2", top_idx
                        render_disease_card(class_names[top_idx], float(probs_ens[top_idx]))
                        render_probability_chart(
                            probs_ens,
                            class_names,
                            f"Probabilitas Ensemble ({w_cnn:.2f} CNN + {w_mnet:.2f} MobileNetV2)",
                        )
                    else:
                        probs = predict_single(models_dict[selected_mode], selected_mode, uploaded_img, torch_mod, tf_mod)
                        top_idx = int(np.argmax(probs))
                        gradcam_model_key, gradcam_class_idx = selected_mode, top_idx
                        render_disease_card(class_names[top_idx], float(probs[top_idx]))
                        render_probability_chart(probs, class_names, f"Probabilitas {selected_mode}")

            if show_gradcam and gradcam_model_key in models_dict:
                st.markdown(f"### Visualisasi Grad-CAM ({gradcam_model_key})")
                with st.spinner("Membuat peta panas aktivasi..."):
                    overlay = make_gradcam_overlay(
                        uploaded_img,
                        models_dict[gradcam_model_key],
                        gradcam_model_key,
                        gradcam_class_idx,
                        torch_mod,
                        tf_mod,
                    )
                if overlay is not None:
                    g1, g2 = st.columns(2)
                    with g1:
                        st.image(uploaded_img, caption="Gambar Asli", use_container_width=True)
                    with g2:
                        st.image(
                            overlay,
                            caption=f"Grad-CAM: fokus area untuk {format_class_label(class_names[gradcam_class_idx])}",
                            use_container_width=True,
                        )
                    st.caption("Area merah/kuning menandakan bagian daun yang paling memengaruhi prediksi model.")
                else:
                    st.info("Grad-CAM tidak dapat dibuat untuk gambar ini.")

# ---------------------------------------------------------------------------
# HALAMAN 2: PERBANDINGAN MODEL
# ---------------------------------------------------------------------------
elif page == "📊 Perbandingan Model":
    st.subheader("Perbandingan Kinerja Model pada Data Test (1.139 Gambar Unik)")
    comp_data = load_json_safe(COMPARISON_JSON_PATH)
    if comp_data is None:
        st.info("File `results/model_comparison.json` belum ditemukan. Jalankan `python train.py` terlebih dahulu.")
    else:
        rows = comp_data.get("models", [])
        df = pd.DataFrame(rows)
        if not df.empty:
            best_row = df.sort_values("macro_f1", ascending=False).iloc[0]
            k1, k2, k3, k4 = st.columns(4)
            with k1:
                st.markdown(
                    f'<div class="kpi-box"><p class="kpi-label">Model Terbaik</p>'
                    f'<p class="kpi-value" style="font-size:1.15rem;">{best_row["model"]}</p></div>',
                    unsafe_allow_html=True,
                )
            with k2:
                st.markdown(
                    f'<div class="kpi-box"><p class="kpi-label">Test Accuracy</p>'
                    f'<p class="kpi-value">{best_row["accuracy"] * 100:.2f}%</p></div>',
                    unsafe_allow_html=True,
                )
            with k3:
                st.markdown(
                    f'<div class="kpi-box"><p class="kpi-label">Macro F1-Score</p>'
                    f'<p class="kpi-value">{best_row["macro_f1"] * 100:.2f}%</p></div>',
                    unsafe_allow_html=True,
                )
            with k4:
                st.markdown(
                    f'<div class="kpi-box"><p class="kpi-label">Weighted F1-Score</p>'
                    f'<p class="kpi-value">{best_row["weighted_f1"] * 100:.2f}%</p></div>',
                    unsafe_allow_html=True,
                )

            if comp_data.get("device_trained"):
                st.caption(
                    f"Dilatih menggunakan **{comp_data.get('framework', 'PyTorch')}** "
                    f"pada **{comp_data['device_trained']}** ({comp_data.get('elapsed_seconds', 0)/60:.1f} menit)."
                )

            st.markdown("### Tabel Ringkasan Metrik")
            display_df = df.copy()
            for col in ["accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"]:
                if col in display_df.columns:
                    display_df[col] = (display_df[col] * 100).map(lambda v: f"{v:.2f}%")
            st.dataframe(display_df, use_container_width=True, hide_index=True)

        st.markdown("### Visualisasi Evaluasi")
        metrics_img = RESULTS_DIR / "metrics_comparison.png"
        if metrics_img.is_file():
            st.image(str(metrics_img), caption="Perbandingan Metrik Evaluasi", use_container_width=True)

        c1, c2 = st.columns(2)
        with c1:
            p = RESULTS_DIR / "training_curves_cnn.png"
            if p.is_file():
                st.image(str(p), caption="Kurva Training — CNN Custom", use_container_width=True)
            cm = RESULTS_DIR / "confusion_matrix_cnn.png"
            if cm.is_file():
                st.image(str(cm), caption="Confusion Matrix — CNN Custom", use_container_width=True)
        with c2:
            p = RESULTS_DIR / "training_curves_mobilenetv2.png"
            if p.is_file():
                st.image(str(p), caption="Kurva Training — MobileNetV2", use_container_width=True)
            cm = RESULTS_DIR / "confusion_matrix_mobilenetv2.png"
            if cm.is_file():
                st.image(str(cm), caption="Confusion Matrix — MobileNetV2", use_container_width=True)

        cm_ens = RESULTS_DIR / "confusion_matrix_ensemble.png"
        if cm_ens.is_file():
            st.image(str(cm_ens), caption="Confusion Matrix — Ensemble Soft Voting", use_container_width=True)

        err_img = RESULTS_DIR / "error_analysis_mobilenetv2.png"
        if err_img.is_file():
            st.image(str(err_img), caption="Analisis Kesalahan — MobileNetV2", use_container_width=True)

        report_files = sorted(RESULTS_DIR.glob("classification_report_*.csv"))
        if report_files:
            st.markdown("### Classification Report per Kelas")
            for rf in report_files:
                label = rf.stem.replace("classification_report_", "").upper()
                with st.expander(f"Lihat Classification Report — {label}"):
                    rdf = pd.read_csv(rf, index_col=0)
                    st.dataframe(rdf, use_container_width=True)

# ---------------------------------------------------------------------------
# HALAMAN 3: TENTANG DATASET
# ---------------------------------------------------------------------------
elif page == "🌿 Tentang Dataset":
    st.subheader("Profil Dataset KopiScan")
    summary = load_json_safe(DATASET_SUMMARY_PATH)
    if summary and "classes" in summary:
        total_unique = summary.get("total_unique", 5700)
        total_train = summary.get("total_train", 4561)
        total_test = summary.get("total_test", 1139)
        raw_total = summary.get("raw_total", 60535)
        dist_df = pd.DataFrame(summary["classes"])
    else:
        total_unique, total_train, total_test, raw_total = 5700, 4561, 1139, 60535
        dist_df = pd.DataFrame(
            [
                {"Kelas": "Cerscospora", "File Mentah": 7681, "Unik": 322, "Train": 258, "Test": 64},
                {"Kelas": "Healthy", "File Mentah": 19483, "Unik": 562, "Train": 450, "Test": 112},
                {"Kelas": "Leaf_Rust", "File Mentah": 8836, "Unik": 1542, "Train": 1234, "Test": 308},
                {"Kelas": "Miner", "File Mentah": 17478, "Unik": 2099, "Train": 1679, "Test": 420},
                {"Kelas": "Phoma", "File Mentah": 7057, "Unik": 1175, "Train": 940, "Test": 235},
            ]
        )

    c1, c2, c3, c4 = st.columns(4)
    for col, lbl, val in [
        (c1, "File Mentah", raw_total),
        (c2, "Gambar Unik", total_unique),
        (c3, "Data Train (80%)", total_train),
        (c4, "Data Test (20%)", total_test),
    ]:
        with col:
            st.markdown(
                f'<div class="kpi-box"><p class="kpi-label">{lbl}</p>'
                f'<p class="kpi-value">{val:,}</p></div>',
                unsafe_allow_html=True,
            )

    st.markdown("### Mengapa Deduplikasi MD5 Penting?")
    st.success(
        "Pemeriksaan hash MD5 menemukan **54.835 file duplikat identik (byte-for-byte)** dari "
        "**60.535 file mentah**. Setelah dibersihkan tersisa **5.700 gambar unik** tanpa *data leakage* "
        "(tetap memenuhi syarat minimal UAP: ≥ 5.000 gambar & ≥ 3 kelas)."
    )
    st.markdown("### Distribusi Kelas")
    st.dataframe(dist_df, use_container_width=True, hide_index=True)
    if {"Kelas", "Train", "Test"}.issubset(dist_df.columns):
        fig, ax = plt.subplots(figsize=(7.5, 3.6))
        x = np.arange(len(dist_df))
        width = 0.36
        ax.bar(x - width / 2, dist_df["Train"], width, label="Train (80%)", color="#1B4332")
        ax.bar(x + width / 2, dist_df["Test"], width, label="Test (20%)", color="#D97706")
        ax.set_xticks(x)
        ax.set_xticklabels(dist_df["Kelas"])
        ax.set_ylabel("Jumlah Gambar")
        ax.set_title("Distribusi Gambar Unik per Kelas (Stratified 80/20)", color="#1B4332", fontweight="bold")
        ax.legend()
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    st.markdown("### Sumber Data")
    st.markdown(
        "- **Coffee Leaf Diseases (`archive (6)`)** — Kaggle (Healthy, Rust, Miner, Phoma)\n"
        "- **JMuBEN Coffee Leaf Dataset** — Jomo Kenyatta University of Agriculture and Technology "
        "(Healthy, Leaf rust, Miner, Phoma, Cerscospora)\n"
        "- Pembagian *stratified* berdasarkan `(kelas, sumber dataset)` dengan `SEED = 42`."
    )

# ---------------------------------------------------------------------------
# HALAMAN 4: TENTANG PROYEK
# ---------------------------------------------------------------------------
else:
    st.subheader("Tentang Proyek KopiScan")
    st.markdown(
        """
        **KopiScan** adalah aplikasi kecerdasan buatan berbasis web untuk mengklasifikasikan lima
        kondisi daun kopi: **Healthy**, **Leaf Rust**, **Miner**, **Phoma**, dan **Cerscospora**
        menggunakan **PyTorch**.

        #### Arsitektur & Peningkatan Akurasi
        - **Custom CNN** (*from scratch*, 4 blok Conv2D + BatchNorm + GlobalAveragePooling2D + Dropout).
        - **MobileNetV2** (*two-stage transfer learning* `ImageNet` → *fine-tuning* 5 blok terakhir, BatchNorm frozen).
        - **Ensemble Soft Voting** (bobot dioptimalkan pada *validation set*, bebas bias ke *test set*).
        - **Deduplikasi MD5**, **augmentasi khusus `train`**, **`class_weight` seimbang**, `label_smoothing=0.05`,
          dan visualisasi **Grad-CAM** untuk kedua model.
        """
    )
    st.code(
        "\n".join(
            [
                "KopiScan_UAP/",
                "├── app.py              # Aplikasi web Streamlit (PyTorch)",
                "├── train.py            # Skrip training & evaluasi lengkap (GPU CUDA / CPU)",
                "├── src/",
                "│   ├── models.py       # Arsitektur CustomCNN & MobileNetV2",
                "│   └── disease_info.py # Basis pengetahuan gejala & penanganan",
                "├── models/             # Bobot model (.pth), class_names.json, metadata joblib",
                "├── results/            # Grafik evaluasi, confusion matrix & CSV/JSON metrik",
                "├── requirements.txt    # Dependensi deploy Streamlit Community Cloud",
                "└── README.md           # Dokumentasi GitHub lengkap",
            ]
        ),
        language="text",
    )
