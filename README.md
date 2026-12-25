# ☕ KopiScan: Klasifikasi Penyakit Daun Kopi Menggunakan CNN dan MobileNetV2

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://GANTI-DENGAN-LINK-STREAMLIT-ANDA.streamlit.app)
![Python](https://img.shields.io/badge/Python-3.10--3.12-blue)
![PyTorch](https://img.shields.io/badge/Framework-PyTorch-EE4C2C)
![MobileNetV2 Accuracy](https://img.shields.io/badge/MobileNetV2%20Accuracy-96.58%25-2D6A4F)

Proyek **Ujian Akhir Praktikum (UAP) Pembelajaran Mesin** — Laboratorium Informatika, Universitas Muhammadiyah Malang (UMM).

> **🚀 Buka Aplikasi Langsung:** Klik tombol **Open in Streamlit** di atas (atau tautan di [bagian e. Tautan Demo Langsung](#e-tautan-demo-langsung)) untuk mencoba deteksi penyakit daun kopi langsung dari browser tanpa perlu instalasi.

---

## a. Deskripsi Proyek

### Latar Belakang
Penyakit daun kopi seperti **Karat Daun (*Leaf Rust*)**, **Penggorok Daun (*Miner*)**, **Bercak Phoma (*Phoma*)**, dan **Bercak Daun Cercospora (*Cerscospora*)** dapat menurunkan kualitas dan produktivitas panen secara signifikan jika terlambat dideteksi. Identifikasi manual membutuhkan keahlian khusus dan rentan terhadap kesalahan subjektif.

### Tujuan Pengembangan
1. Membangun dataset gabungan penyakit daun kopi yang **bersih, terdeduplikasi, dan bebas *data leakage***.
2. Melatih dan membandingkan dua arsitektur *deep learning* berbasis **PyTorch**: **Custom CNN** (*from scratch*) dan **MobileNetV2** (*two-stage transfer learning*), serta **Ensemble Soft Voting**.
3. Mengimplementasikan aplikasi AI berbasis web menggunakan **Streamlit** yang menampilkan prediksi kelas, *confidence score*, grafik probabilitas, visualisasi **Grad-CAM**, serta gejala dan rekomendasi penanganan.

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
git clone https://github.com/rafiandwijaya-sudo/KopiScan-UAP.git
cd KopiScan-UAP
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

### 4. (Opsional) Melatih Ulang Model
```bash
# Melatih keduanya dari awal (CNN Custom + MobileNetV2 + Ensemble):
python train.py

# Atau melatih MobileNetV2 saja (menggunakan bobot CNN Custom yang sudah ada):
python train_mobilenetv2.py
```
Skrip otomatis mendeteksi GPU CUDA (atau *fallback* ke CPU), menyimpan model ke `models/`, dan seluruh grafik evaluasi ke `results/`.

### 5. Deploy ke Streamlit Community Cloud
1. Buka [share.streamlit.io](https://share.streamlit.io) dan login dengan akun GitHub.
2. Klik **Create app** → pilih repositori ini → **Branch:** `main` → **Main file path:** `app.py`.
3. Klik **Deploy!** → salin URL `https://...streamlit.app` yang dihasilkan ke tautan tombol **Open in Streamlit** dan bagian **e. Tautan Demo Langsung** di README ini.

---

## c. Deskripsi Model

### 1. Model 1: Custom CNN (`src/models.py` — *From Scratch*)
- **File bobot**: `models/cnn_custom_kopiscan.pth` (**4,76 MB**, **1.240.549 parameter**), dilatih pada **NVIDIA GeForce GTX 1650** (`SEED = 42`).
- **Input**: `224 × 224 × 3`, normalisasi `[0, 1]` (`ToTensor`).
- **Arsitektur**: 4 blok konvolusi (`32 → 64 → 128 → 256` filter; masing-masing `2× Conv2d(3×3) + BatchNorm2d + ReLU + MaxPool2d(2)` dengan `Dropout2d` pada blok 3 & 4), `AdaptiveAvgPool2d(1)`, `Linear(256 → 256) + BatchNorm1d + ReLU + Dropout(0.45)`, dan output `Linear(256 → 5)`.
- **Pelatihan**: `AdamW(lr=1e-3, weight_decay=1e-4)`, `ReduceLROnPlateau`, `EarlyStopping`, `CrossEntropyLoss(weight=balanced, label_smoothing=0.05)`, serta augmentasi khusus data `train` (`RandomResizedCrop`, `Horizontal/VerticalFlip`, `RandomRotation`, `ColorJitter`).

### 2. Model 2: MobileNetV2 (`src/models.py` — *Two-Stage Transfer Learning*)
- **File bobot**: `models/mobilenetv2_kopiscan.pth` (**9,98 MB**, **2.553.349 parameter**), dilatih pada **NVIDIA GeForce GTX 1650** (`SEED = 42`, ~20,1 menit).
- **Input**: `224 × 224 × 3`, normalisasi standar `ImageNet` (`mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]`).
- **Backbone**: `MobileNetV2(IMAGENET1K_V1)` dengan head baru: `Dropout(0.40) → Linear(1280 → 256) → BatchNorm1d → ReLU → Dropout(0.30) → Linear(256 → 5)`.
- **Tahap 1 (*Feature Extraction*, 10 epoch)**: seluruh backbone dibekukan, melatih classification head (`lr=1e-3`).
- **Tahap 2 (*Fine-Tuning*, 12 epoch)**: 5 blok terakhir (`features[14:]`, `1.992.837` *trainable params*) dibuka sambil menjaga seluruh `BatchNorm2d` tetap *frozen* (`lr=5e-5` → turun otomatis via `ReduceLROnPlateau`). Model terbaik dipilih dari Epoch 9 Stage 2 (`va_loss = 0,3824`, `va_acc = 98,25%`).

### 3. Bonus Kreativitas: Ensemble Soft Voting & Grad-CAM
- **Ensemble Soft Voting**: menggabungkan probabilitas kedua model (`w_cnn * P_cnn + w_mnet * P_mnet`). Bobot optimal dioptimalkan pada **data validasi** (bukan `test`) menghasilkan **`0,15 CNN + 0,85 MobileNetV2`** (`val macro-F1 = 0,9896`).
- **Explainable AI (Grad-CAM)**: tersedia untuk **CNN Custom** maupun **MobileNetV2** di aplikasi web guna menyoroti bagian daun yang memengaruhi keputusan model.
- **UI/UX Streamlit**: tema agritech kopi responsif, input unggah file / kamera langsung, mode **Bandingkan Kedua Model**, serta kartu gejala & rekomendasi penanganan 5 kelas penyakit.

---

## d. Hasil dan Analisis

### Ringkasan Perbandingan Model pada Data Test (1.139 Gambar Unik)

| Model | Parameter | Accuracy | Macro Precision | Macro Recall | Macro F1-Score | Weighted F1-Score |
|---|---:|---:|---:|---:|---:|---:|
| CNN Custom | 1.240.549 | 88,15% | 84,96% | 90,03% | 87,07% | 88,25% |
| **MobileNetV2 (Terbaik)** | 2.553.349 | **96,58%** | **96,21%** | **97,63%** | **96,87%** | **96,58%** |
| Ensemble (0,15 CNN + 0,85 MobileNetV2) | 3.793.898 | 96,49% | 96,16% | 97,58% | 96,81% | 96,49% |

![Perbandingan Metrik Evaluasi](results/metrics_comparison.png)

### Classification Report per Kelas — Perbandingan CNN Custom vs MobileNetV2

**CNN Custom (`results/classification_report_cnn.csv`)**

| Kelas | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| `Cerscospora` | 81,58% | 96,88% | 88,57% | 64 |
| `Healthy` | 72,79% | 88,39% | 79,84% | 112 |
| `Leaf_Rust` | 87,89% | 82,47% | 85,09% | 308 |
| `Miner` | 97,33% | 86,67% | 91,69% | 420 |
| `Phoma` | 85,23% | 95,74% | 90,18% | 235 |

**MobileNetV2 (`results/classification_report_mobilenetv2.csv`)**

| Kelas | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| `Cerscospora` | 96,97% | **100,00%** | 98,46% | 64 |
| `Healthy` | 93,97% | 97,32% | 95,61% | 112 |
| `Leaf_Rust` | 92,62% | 97,73% | 95,10% | 308 |
| `Miner` | **100,00%** | 93,10% | 96,42% | 420 |
| `Phoma` | 97,51% | **100,00%** | **98,74%** | 235 |

### Analisis Kinerja
1. **Keunggulan Transfer Learning (MobileNetV2)**: MobileNetV2 meningkatkan **Accuracy sebesar +8,43 poin persen** (`88,15% → 96,58%`) dan **Macro F1-Score sebesar +9,80 poin persen** (`87,07% → 96,87%`). Fitur visual awal hasil prapelatihan `ImageNet` jauh lebih efektif mengenali tekstur halus bercak penyakit dibanding CNN yang dilatih dari nol pada 3.648 gambar.
2. **Perbaikan drastis pada kelas tersulit (`Healthy`)**: F1-Score kelas `Healthy` melonjak dari **79,84%** (CNN Custom) menjadi **95,61%** (MobileNetV2), dengan Precision naik dari **72,79%** menjadi **93,97%**.
3. **Kelas minoritas (`Cerscospora`) & `Phoma` sempurna dalam Recall**: kombinasi `class_weight='balanced'`, `label_smoothing=0.05`, dan *fine-tuning* menghasilkan **Recall 100,00%** pada `Cerscospora` (64/64) maupun `Phoma` (235/235), dan **Precision 100,00%** pada `Miner`.
4. **Mengapa Ensemble sedikit di bawah MobileNetV2 (96,49% vs 96,58%)?**: selisihnya hanya 1 gambar dari 1.139 data test. Karena MobileNetV2 jauh lebih kuat (+9,80% Macro F1 dibanding CNN Custom), pencampuran probabilitas dengan bobot 0,15 dari CNN Custom sedikit menggeser keputusan pada 1 sampel yang berada di batas (*borderline*). Oleh karena itu, **MobileNetV2** direkomendasikan sebagai model utama inferensi.
5. **Error Analysis**: MobileNetV2 hanya membuat **39 kesalahan prediksi dari 1.139 gambar test** (tingkat kesalahan **3,42%**), mayoritas berasal dari kasus `Miner` stadium awal atau pencahayaan ekstrem (lihat visualisasi di bawah).

### Kurva Pelatihan, Confusion Matrix & Error Analysis

![Kurva Pelatihan CNN Custom](results/training_curves_cnn.png)

![Kurva Pelatihan MobileNetV2](results/training_curves_mobilenetv2.png)

![Confusion Matrix CNN Custom](results/confusion_matrix_cnn.png)

![Confusion Matrix MobileNetV2](results/confusion_matrix_mobilenetv2.png)

![Confusion Matrix Ensemble](results/confusion_matrix_ensemble.png)

![Error Analysis MobileNetV2](results/error_analysis_mobilenetv2.png)

---

## e. Tautan Demo Langsung

- **Aplikasi Web (Streamlit Community Cloud):** [https://GANTI-DENGAN-LINK-STREAMLIT-ANDA.streamlit.app](https://GANTI-DENGAN-LINK-STREAMLIT-ANDA.streamlit.app) *(perbarui URL ini setelah klik Deploy di Streamlit Cloud)*
- **Repositori GitHub:** [https://github.com/rafiandwijaya-sudo/KopiScan-UAP](https://github.com/rafiandwijaya-sudo/KopiScan-UAP)

---

## Struktur Repositori

```text
KopiScan_UAP/
├── app.py                      # Aplikasi web Streamlit (PyTorch + Grad-CAM)
├── train.py                    # Skrip training lengkap (CNN Custom + MobileNetV2 + Ensemble)
├── train_mobilenetv2.py        # Skrip training MobileNetV2 (memakai ulang bobot CNN Custom)
├── KopiScan_Training.ipynb     # Notebook pendamping EDA & visualisasi hasil
├── pyproject.toml              # Konfigurasi dependensi PDM
├── requirements.txt            # Dependensi pip & Streamlit Community Cloud
├── .streamlit/config.toml      # Tema visual KopiScan
├── src/
│   ├── __init__.py
│   ├── models.py               # Arsitektur CustomCNN & MobileNetV2
│   └── disease_info.py         # Pengetahuan gejala & rekomendasi penanganan
├── models/
│   ├── cnn_custom_kopiscan.pth (4,76 MB)
│   ├── mobilenetv2_kopiscan.pth (9,98 MB)
│   ├── class_names.json
│   └── kopiscan_metadata.joblib
├── results/
│   ├── class_distribution.png
│   ├── sample_images.png
│   ├── metrics_comparison.png
│   ├── training_curves_cnn.png
│   ├── training_curves_mobilenetv2.png
│   ├── confusion_matrix_cnn.png
│   ├── confusion_matrix_mobilenetv2.png
│   ├── confusion_matrix_ensemble.png
│   ├── error_analysis_mobilenetv2.png
│   ├── classification_report_*.csv
│   ├── dataset_summary.json
│   ├── model_comparison.csv
│   └── model_comparison.json
└── README.md                   # Dokumentasi proyek
```

---

## Ringkasan Tanya Jawab untuk Presentasi Asisten

1. **Mengapa menghapus duplikat dari 60.535 menjadi 5.700 gambar?**
   Agar tidak terjadi *data leakage* (gambar identik masuk ke `train` sekaligus `test`). Setelah dibersihkan dengan hash MD5, tersisa 5.700 gambar unik yang tetap memenuhi syarat minimal ≥ 5.000 gambar.
2. **Mengapa MobileNetV2 (96,58%) jauh mengungguli CNN Custom (88,15%)?**
   MobileNetV2 menggunakan *transfer learning* (`ImageNet`) sehingga sudah memiliki ekstraktor fitur tepi, warna, dan tekstur yang matang sebelum di-*fine-tune* ke daun kopi, sedangkan CNN Custom belajar dari nol dengan data terbatas (3.648 gambar latih).
3. **Mengapa `BatchNormalization` dibekukan saat *fine-tuning* MobileNetV2?**
   Agar statistik *running mean* dan *variance* dari `ImageNet` tidak berubah drastis saat dilatih ulang dengan *learning rate* kecil dan ukuran dataset yang lebih sedikit.
4. **Mengapa `Macro F1-Score` penting selain `Accuracy`?**
   Karena jumlah data tiap kelas tidak seimbang (`Miner` 2.099 vs `Cerscospora` 322). `Macro F1` memberi bobot setara pada tiap kelas sehingga performa kelas minoritas tetap terlihat jelas.
5. **Mengapa bobot *ensemble* dicari di *validation set* dan bukan *test set*?**
   Agar `test set` tetap murni sebagai tolok ukur akhir tanpa memengaruhi keputusan desain model apa pun.
6. **Mengapa hasil Ensemble (96,49%) sedikit di bawah MobileNetV2 tunggal (96,58%)?**
   Karena selisih performa kedua model cukup besar (+9,80% Macro F1), sehingga suara 15% dari CNN Custom sedikit mengganggu 1 sampel *borderline*. Temuan ini menunjukkan pentingnya evaluasi empiris dan tidak sekadar mengasumsikan *ensemble* selalu lebih tinggi.
