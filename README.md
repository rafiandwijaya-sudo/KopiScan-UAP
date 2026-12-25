# ☕ KopiScan: Klasifikasi Penyakit Daun Kopi Menggunakan CNN dan MobileNetV2

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://GANTI-DENGAN-LINK-STREAMLIT-ANDA.streamlit.app)
![Python](https://img.shields.io/badge/Python-3.10--3.12-blue)
![PyTorch](https://img.shields.io/badge/Framework-PyTorch-EE4C2C)
![Accuracy](https://img.shields.io/badge/Test%20Accuracy-88.15%25-2D6A4F)

Proyek **Ujian Akhir Praktikum (UAP) Pembelajaran Mesin** — Laboratorium Informatika, Universitas Muhammadiyah Malang (UMM).

> **🚀 Buka Aplikasi Langsung:** Klik tombol **Open in Streamlit** di atas (atau tautan di [bagian e. Tautan Demo Langsung](#e-tautan-demo-langsung)) untuk mencoba deteksi penyakit daun kopi langsung dari browser tanpa perlu instalasi.

---

## a. Deskripsi Proyek

### Latar Belakang
Penyakit daun kopi seperti **Karat Daun (*Leaf Rust*)**, **Penggorok Daun (*Miner*)**, **Bercak Phoma (*Phoma*)**, dan **Bercak Daun Cercospora (*Cerscospora*)** dapat menurunkan kualitas dan produktivitas panen secara signifikan jika terlambat dideteksi. Identifikasi manual membutuhkan keahlian khusus dan rentan terhadap kesalahan subjektif.

### Tujuan Pengembangan
1. Membangun dataset gabungan penyakit daun kopi yang **bersih, terdeduplikasi, dan bebas *data leakage***.
2. Menerapkan dan membandingkan arsitektur *deep learning* berbasis **PyTorch**: **Custom CNN** (*from scratch*) dan **MobileNetV2** (*two-stage transfer learning*), serta **Ensemble Soft Voting**.
3. Menerapkan aplikasi AI berbasis web menggunakan **Streamlit** yang menampilkan prediksi kelas, *confidence score*, grafik probabilitas, visualisasi **Grad-CAM**, serta gejala dan rekomendasi penanganan.

### Sumber & Pembersihan Dataset
Dataset gabungan (`KopiScan_Dataset`) berasal dari dua sumber publik:
1. **Coffee Leaf Diseases (`archive (6)`)** — Kaggle (4 kelas: `Healthy`, `Miner`, `Phoma`, `Rust` → `Leaf_Rust`).
2. **JMuBEN Coffee Leaf Dataset** — Jomo Kenyatta University of Agriculture and Technology (5 kelas: `Healthy`, `Leaf rust` → `Leaf_Rust`, `Miner`, `Phoma`, `Cerscospora`).

Pemeriksaan hash MD5 (*byte-for-byte*) menemukan **54.835 file duplikat identik** dari total **60.535** file mentah. Setelah dibersihkan, tersisa **5.700 gambar unik** (memenuhi syarat minimal UAP: ≥ 5.000 gambar dan ≥ 3 kelas target).

| Kelas | File Mentah | Gambar Unik | Train (80%) | Test (20%) |
|---|---:|---:|---:|---:|
| `Cerscospora` | 7.681 | 322 | 258 | 64 |
| `Healthy` | 19.483 | 562 | 450 | 112 |
| `Leaf_Rust` | 8.836 | 1.542 | 1.234 | 308 |
| `Miner` | 17.478 | 2.099 | 1.679 | 420 |
| `Phoma` | 7.057 | 1.175 | 940 | 235 |
| **Total** | **60.535** | **5.700** | **4.561** | **1.139** |

Pembagian dilakukan secara *stratified* berdasarkan `(kelas, sumber dataset)` dengan `SEED = 42`. Saat training, `train/` (4.561 gambar) dibagi lagi secara *stratified* menjadi **3.648 data latih** dan **913 data validasi**, sedangkan **1.139 data `test/`** murni hanya dipakai pada evaluasi akhir.

![Distribusi Kelas Dataset KopiScan](results/class_distribution.png)

![Sampel Gambar per Kelas](results/sample_images.png)

---

## b. Langkah-Langkah Instalasi & Menjalankan Aplikasi

### 1. Clone Repositori
```bash
git clone https://github.com/<USERNAME_ANDA>/<NAMA_REPO>.git
cd <NAMA_REPO>
```

### 2. Pasang Dependensi

**Opsi A — Menggunakan `pip` + Virtual Environment:**
```powershell
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

**Opsi B — Menggunakan PDM:**
```bash
pdm install
```

### 3. Menjalankan Aplikasi Web (Streamlit)
```powershell
# Windows (jika venv tidak diaktifkan):
.\.venv\Scripts\streamlit.exe run app.py

# Atau jika venv sudah aktif / Linux / macOS:
streamlit run app.py
```
Buka browser ke **`http://localhost:8501`**.

### 4. (Opsional) Melatih Ulang / Melengkapi Model
```bash
python train.py
```
Skrip `train.py` otomatis mendeteksi GPU CUDA (atau fallback ke CPU), melatih **CNN Custom**, **MobileNetV2 (Stage 1 + Fine-Tuning)**, serta **Ensemble Soft Voting**, lalu menyimpan bobot ke `models/` dan seluruh grafik evaluasi ke `results/`.

### 5. Deploy ke Streamlit Community Cloud
1. Buka [share.streamlit.io](https://share.streamlit.io) dan login dengan akun GitHub.
2. Klik **Create app** → pilih repositori ini → **Branch:** `main` → **Main file path:** `app.py`.
3. Klik **Deploy!** → salin URL `https://...streamlit.app` yang dihasilkan ke tautan tombol **Open in Streamlit** dan bagian **e. Tautan Demo Langsung** di README ini.

---

## c. Deskripsi Model

### 1. Model 1: Custom CNN (`src/models.py` — *From Scratch*)
- **Status**: ✅ Selesai dilatih (`models/cnn_custom_kopiscan.pth`, **4,76 MB**, **1.240.549 parameter**) pada **NVIDIA GeForce GTX 1650** (`SEED = 42`).
- **Input**: `224 × 224 × 3`, normalisasi `[0, 1]` (`ToTensor`).
- **Arsitektur**: 4 blok konvolusi (`32 → 64 → 128 → 256` filter; masing-masing `2× Conv2d(3×3) + BatchNorm2d + ReLU + MaxPool2d(2)` dengan `Dropout2d` pada blok 3 & 4), `AdaptiveAvgPool2d(1)`, `Linear(256 → 256) + BatchNorm1d + ReLU + Dropout(0.45)`, dan output `Linear(256 → 5)`.
- **Pelatihan**: `AdamW(lr=1e-3, weight_decay=1e-4)`, `ReduceLROnPlateau`, `EarlyStopping`, `CrossEntropyLoss(weight=balanced, label_smoothing=0.05)`, serta augmentasi khusus data `train` (`RandomResizedCrop`, `Horizontal/VerticalFlip`, `RandomRotation`, `ColorJitter`).

### 2. Model 2: MobileNetV2 (*Two-Stage Transfer Learning*, disiapkan di `src/models.py` & `train.py`)
- **Input**: `224 × 224 × 3`, normalisasi standar ImageNet.
- **Backbone**: `MobileNetV2(IMAGENET1K_V1)` dengan head `Dropout(0.40) → Linear(1280 → 256) → BatchNorm1d → ReLU → Dropout(0.30) → Linear(256 → 5)`.
- **Tahap 1 (*Feature Extraction*)**: backbone dibekukan, melatih classification head (`lr=1e-3`).
- **Tahap 2 (*Fine-Tuning*)**: 5 blok terakhir (`features[14:]`) dibuka sambil menjaga seluruh `BatchNorm2d` tetap *frozen* (`lr=5e-5`).
- **Status**: ⏳ Siap dijalankan melalui `python train.py` untuk melengkapi perbandingan & **Ensemble Soft Voting**.

### 3. Fitur Kreativitas Aplikasi Web (`app.py`)
- Antarmuka responsif bertema agritech kopi (hijau daun & cokelat kopi).
- Input fleksibel: **unggah file** (`JPG`/`JPEG`/`PNG`) maupun **kamera langsung**.
- **Explainable AI (Grad-CAM)** untuk menyoroti area daun yang memengaruhi keputusan model.
- Kartu gejala visual & rekomendasi penanganan praktis untuk tiap kelas penyakit.
- Dashboard **Perbandingan Model** & **Tentang Dataset** otomatis membaca artefak dari `results/`.

---

## d. Hasil dan Analisis

### Ringkasan Metrik Evaluasi pada Data Test (1.139 Gambar Unik)

| Model | Parameter | Accuracy | Macro Precision | Macro Recall | Macro F1-Score | Weighted F1-Score |
|---|---:|---:|---:|---:|---:|---:|
| **CNN Custom** | 1.240.549 | **88,15%** | **84,96%** | **90,03%** | **87,07%** | **88,25%** |
| MobileNetV2 | — | *(belum dilatih)* | *(—)* | *(—)* | *(—)* | *(—)* |
| Ensemble (Soft Voting) | — | *(otomatis setelah MobileNetV2)* | *(—)* | *(—)* | *(—)* | *(—)* |

### Classification Report per Kelas — CNN Custom

| Kelas | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| `Cerscospora` | 81,58% | **96,88%** | 88,57% | 64 |
| `Healthy` | 72,79% | 88,39% | 79,84% | 112 |
| `Leaf_Rust` | 87,89% | 82,47% | 85,09% | 308 |
| `Miner` | **97,33%** | 86,67% | **91,69%** | 420 |
| `Phoma` | 85,23% | 95,74% | 90,18% | 235 |
| **Macro Avg** | **84,96%** | **90,03%** | **87,07%** | **1.139** |
| **Weighted Avg** | **88,98%** | **88,15%** | **88,25%** | **1.139** |

### Analisis Singkat
- **Keberhasilan menangani kelas minoritas**: meskipun `Cerscospora` memiliki jumlah data paling sedikit (258 train / 64 test), penggunaan `class_weight='balanced'` dan augmentasi berhasil mendorong **Recall hingga 96,88%** dan **F1-Score 88,57%**.
- **Kelas terkuat**: `Miner` meraih **Precision 97,33%** & **F1 91,69%**, sedangkan `Phoma` meraih **Recall 95,74%** & **F1 90,18%** karena pola bercak/gerekan visual yang tegas.
- **Tantangan utama**: `Healthy` memiliki Precision paling rendah (**72,79%**), umumnya akibat daun yang terinfeksi stadium awal (bercak sangat halus) menyerupai daun sehat. Penggunaan *transfer learning* MobileNetV2 diharapkan dapat mempertajam pembedaan tekstur halus tersebut.

### Kurva Pelatihan & Confusion Matrix (CNN Custom)

![Kurva Pelatihan CNN Custom](results/training_curves_cnn.png)

![Confusion Matrix CNN Custom](results/confusion_matrix_cnn.png)

---

## e. Tautan Demo Langsung

- **Aplikasi Web (Streamlit Community Cloud):** [https://GANTI-DENGAN-LINK-STREAMLIT-ANDA.streamlit.app](https://GANTI-DENGAN-LINK-STREAMLIT-ANDA.streamlit.app) *(perbarui URL ini setelah klik Deploy di Streamlit Cloud)*
- **Repositori GitHub:** `https://github.com/<USERNAME_ANDA>/<NAMA_REPO>`

---

## Struktur Repositori

```text
KopiScan_UAP/
├── app.py                   # Aplikasi web Streamlit (PyTorch + Grad-CAM)
├── train.py                 # Skrip training & evaluasi (CNN Custom, MobileNetV2, Ensemble)
├── KopiScan_Training.ipynb  # Notebook pendamping EDA & visualisasi hasil
├── pyproject.toml           # Konfigurasi dependensi PDM
├── requirements.txt         # Dependensi pip & Streamlit Community Cloud
├── .streamlit/config.toml   # Tema visual KopiScan
├── src/
│   ├── __init__.py
│   ├── models.py            # Arsitektur CustomCNN & MobileNetV2
│   └── disease_info.py      # Pengetahuan gejala & rekomendasi penanganan
├── models/
│   ├── cnn_custom_kopiscan.pth
│   ├── class_names.json
│   └── kopiscan_metadata.joblib
├── results/
│   ├── class_distribution.png
│   ├── sample_images.png
│   ├── training_curves_cnn.png
│   ├── confusion_matrix_cnn.png
│   ├── classification_report_cnn.csv
│   ├── dataset_summary.json
│   ├── model_comparison.csv
│   └── model_comparison.json
└── README.md                # Dokumentasi proyek
```

---

## Ringkasan Tanya Jawab untuk Presentasi Asisten

1. **Mengapa menghapus duplikat dari 60.535 menjadi 5.700 gambar?**
   Agar tidak terjadi *data leakage* (gambar identik masuk ke `train` sekaligus `test`). Setelah dibersihkan dengan hash MD5, tersisa 5.700 gambar unik yang tetap memenuhi syarat minimal ≥ 5.000 gambar.
2. **Mengapa memakai `Macro F1-Score` selain `Accuracy`?**
   Karena jumlah data tiap kelas tidak seimbang (`Miner` 2.099 vs `Cerscospora` 322). `Macro F1` memberi bobot setara pada tiap kelas sehingga performa kelas minoritas tetap terlihat jelas.
3. **Bagaimana cara model tetap akurat pada `Cerscospora` (Recall 96,88%)?**
   Dengan menerapkan `class_weight='balanced'`, `label_smoothing=0.05`, dan augmentasi gambar hanya pada data `train`.
4. **Apa fungsi Grad-CAM pada aplikasi web?**
   Untuk menjelaskan keputusan model (*Explainable AI*) dengan menyoroti area daun (merah/kuning) yang paling berkontribusi terhadap hasil prediksi.
5. **Mengapa `data test` dipisahkan dari awal dan tidak diaugmentasi?**
   Agar evaluasi benar-benar objektif dan mencerminkan performa model terhadap foto daun kopi baru di dunia nyata.
