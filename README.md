# Prediksi Harga Penawaran Rumah Kota Malang — LightGBM + Bayesian Optimization

Dokumentasi lengkap eksperimen Tugas Akhir:  
**"Penerapan LightGBM Berbasis Optimasi Hyperparameter Bayesian untuk Prediksi Harga Penawaran Rumah di Kota Malang"**  
Oleh: Farand Febriansyah (5027231084) — Departemen Teknologi Informasi, ITS.

> **Status saat ini:** Seluruh pipeline (`01`–`08`), backend FastAPI (`app/`), integrasi ke `Website/aksara`, dan `38/38` tes otomatis (`pytest`) sudah selesai dan berjalan.  
> **Catatan penting:** Tahap `06_tuning.py` baru dijalankan dalam mode `--smoke` (5 trial × 1 seed). Jalankan tanpa `--smoke` untuk menghasilkan angka final Bab 4 (`100 trials × 5 seeds`).

---

## Daftar Isi
0. [Latar Belakang Metodologi: Kenapa LightGBM, Bayesian Optimization, NJOP, & Harga Penawaran?](#0-latar-belakang-metodologi-kenapa-lightgbm-bayesian-optimization-njop--harga-penawaran)
1. [Gambaran Besar: Bagaimana Sistem Ini Bekerja?](#1-gambaran-besar-bagaimana-sistem-ini-bekerja)
2. [Penjelasan Pipeline Tahap demi Tahap (`01`–`08`)](#2-penjelasan-pipeline-tahap-demi-tahap-0108)
3. [Kenapa Banyak File CSV? (Kamus Lengkap Semua File)](#3-kenapa-banyak-file-csv-kamus-lengkap-semua-file)
4. [Integrasi Backend (`Model/app`) & Website (`Website/aksara`)](#4-integrasi-backend-modelapp--website-websiteaksara)
5. [Cara Menjalankan (Setup, Pipeline, Tuning Penuh, Web, Tes)](#5-cara-menjalankan-setup-pipeline-tuning-penuh-web-tes)
6. [Keputusan Metodologi & Keterbatasan (Untuk Bab 3 & Bab 4)](#6-keputusan-metodologi--keterbatasan-untuk-bab-3--bab-4)

---

## 0. Latar Belakang Metodologi: Kenapa LightGBM, Bayesian Optimization, NJOP, & Harga Penawaran?

Bagian ini merangkum **alasan ilmiah dan praktis** di balik pemilihan metode dan dataset pada Tugas Akhir ini (sangat berguna untuk bahan presentasi bimbingan dan sidang):

### A. Kenapa Memilih Algoritma LightGBM & Apa Hubungannya dengan Dataset Ini?
Dataset properti Kota Malang pada penelitian ini (`12.799` listing unik dengan 8 fitur: `luas_tanah_m2`, `luas_bangunan_m2`, `jumlah_kamar_tidur`, `jumlah_kamar_mandi`, `njop_bumi_m2`, `njop_bangunan_m2`, `kecamatan`, `kelurahan`) memiliki karakteristik khusus yang sangat cocok ditangani oleh **LightGBM**:

1. **Hubungan Non-Linear & Interaksi Kompleks Antar Fitur:**
   Harga rumah tidak naik secara garis lurus (linear). Pertambahan luas bangunan 50 m² di pusat kota (`Klojen` atau `Lowokwaru` dengan NJOP tinggi) menghasilkan lonjakan harga yang jauh lebih besar dibandingkan pertambahan luas yang sama di pinggiran kota. LightGBM membangun ratusan pohon keputusan secara bertahap dengan strategi pertumbuhan ***leaf-wise* (*best-first*)**—yaitu membelah cabang daun yang memberikan penurunan error terbesar—sehingga mampu menangkap interaksi non-linear antara ukuran fisik dan lokasi secara tajam (terbukti menurunkan MAPE dari `33,75%` pada Ridge Regression menjadi `26,20%` pada LightGBM).
2. **Menangani Fitur Kategorikal Ber-Kardinalitas Tinggi Secara *Native* (57 Kelurahan):**
   Dataset memiliki 5 kecamatan dan **57 kelurahan**. Pada model regresi linear, SVR, atau GBDT konvensional, 57 kelurahan harus diubah dengan *One-Hot Encoding* menjadi 57 kolom biner (`0/1`) terpisah yang membuat matriks fitur bengkak dan renggang (*sparse*). LightGBM memiliki fitur ***native categorical handling*** (`categorical_feature=['kecamatan', 'kelurahan']`) yang otomatis mengurutkan dan mengelompokkan 57 kelurahan berdasarkan nilai gradien target pada setiap belahan pohon (*optimal many-vs-many categorical splitting*), sehingga cukup memakai 1 kolom `kelurahan` dan 1 kolom `kecamatan` hasil *label encoding*.
3. **Menangani Nilai Kosong (`NaN`) Secara *Native* (Kasus Kelurahan Kotalama):**
   Pada data referensi NJOP Bapenda, Kelurahan `Kotalama` (Kecamatan Kedungkandang) belum memiliki data NJOP (`njop_bumi_m2` dan `njop_bangunan_m2` bernilai `NaN`). LightGBM tidak error saat menemui `NaN` dan tidak memaksa kita mengarang angka NJOP palsu; algoritma ini otomatis mengalokasikan sampel `NaN` ke cabang kiri atau kanan yang menghasilkan *loss* terkecil.
4. **Tahan Terhadap Multikolinearitas & Nilai Ekstrem Fitur Input:**
   Hasil EDA menunjukkan fitur fisik saling berkorelasi kuat (`luas_bangunan_m2`, `luas_tanah_m2`, `jumlah_kamar_mandi`, dan `jumlah_kamar_tidur` memiliki korelasi Spearman `0,68–0,85`), serta terdapat listing rumah kost dengan > 20 kamar. Berbeda dengan regresi linear yang koefisiennya menjadi tidak stabil saat terjadi multikolinearitas, pohon keputusan LightGBM membelah data berdasarkan ambang batas (*threshold*) sehingga kebal terhadap multikolinearitas dan perbedaan satuan (m² vs Rupiah/m² vs jumlah kamar).
5. **Efisiensi Komputasi Tinggi (GOSS & EFB) dan Terintegrasi dengan TreeSHAP C++:**
   Melalui mekanisme *Gradient-based One-Side Sampling (GOSS)* dan *Exclusive Feature Bundling (EFB)*, LightGBM sangat cepat dilatih pada puluhan ribu baris data (penting saat menjalankan *5-fold cross-validation* ratusan *trial*). Selain itu, LightGBM mendukung perhitungan **TreeSHAP eksak (`pred_contrib=True`)** langsung di mesin C++-nya dalam waktu < 5 milidetik per prediksi untuk ditampilkan di aplikasi web.

### B. Kenapa Menggunakan Optimasi Hyperparameter Bayesian (Optuna TPE)?
1. **Sensitivitas Pertumbuhan *Leaf-Wise* pada LightGBM:**
   Karena LightGBM menumbuhkan pohon secara *leaf-wise*, penggunaan parameter bawaan (*default*: `num_leaves=31`, `max_depth=-1`, `learning_rate=0.1`, `n_estimators=100`) belum tentu sesuai dengan tingkat *noise* data harga properti Kota Malang—bisa terlalu kaku (*underfitting*) atau terlalu menghafal data latih (*overfitting*).
2. **Kelemahan Grid Search & Random Search pada Ruang Pencarian 8–9 Dimensi:**
   Penelitian ini mengoptimalkan 8 hyperparameter sekaligus (`learning_rate`, `num_leaves`, `max_depth`, `min_child_samples`, `subsample`, `colsample_bytree`, `reg_alpha`, `reg_lambda`) ditambah jumlah pohon (`n_estimators`) melalui *early stopping* pada *5-fold CV*:
   - **Grid Search:** Mencoba seluruh kombinasi titik secara kaku; dengan 8 parameter kontinu dan diskrit, jumlah kombinasinya meledak secara eksponensial (*curse of dimensionality*) dan memakan waktu sangat lama.
   - **Random Search:** Memilih kombinasi parameter secara acak di setiap *trial* tanpa pernah belajar dari *trial* sebelumnya (tidak memiliki memori atas area parameter mana yang bagus).
3. **Cara Kerja & Keunggulan Bayesian Optimization (Tree-structured Parzen Estimator / TPE):**
   - Menggunakan pendekatan sekuensial berbasis ***surrogate model*** probabilistik.
   - Setelah mengevaluasi sejumlah *trial* awal, algoritma **TPE** (di pustaka Optuna) membagi riwayat *trial* menjadi dua distribusi kepadatan peluang:
     - $l(x)$: distribusi konfigurasi hyperparameter yang menghasilkan error validasi (`rmse_log`) terbaik/terendah.
     - $g(x)$: distribusi konfigurasi hyperparameter sisanya yang menghasilkan error lebih buruk.
   - Pada *trial* berikutnya, TPE memilih kandidat hyperparameter yang memaksimalkan *Expected Improvement* melalui rasio $l(x) / g(x)$ (area yang peluang suksesnya tinggi menurut $l(x)$ dan peluang gagalnya rendah menurut $g(x)$).
   - **Dampaknya:** Pencarian menjadi jauh lebih cerdas dan terarah, berhasil menemukan konfigurasi optimal (`learning_rate=0,0249`, `num_leaves=74`, `max_depth=7`, `min_child_samples=32`, `subsample=0,8447`, `colsample_bytree=0,6558`, `n_estimators=635`) yang meningkatkan $R^2$ dari `0,5691` (Default) menjadi `0,5994` ($R^2$ skala log `0,8687`) dan menurunkan RMSE sebesar `Rp 75,95 juta`.

### C. Kenapa Menggunakan Fitur NJOP per Kelurahan (dan Bagaimana Dipakai di Train/Test)?
- **Masalah Jika Hanya Memakai Nama Kelurahan:** Jika model hanya diberi label `kelurahan` (0 s.d. 56), model pohon keputusan memperlakukan kelurahan semata-mata sebagai kode kategori tanpa tahu urutan nilai ekonomis lahannya (terutama pada kelurahan yang jumlah sampel rumahnya sedikit).
- **Peran NJOP (`njop_bumi_m2` & `njop_bangunan_m2`):** NJOP adalah nilai dasar tanah dan bangunan per $\text{m}^2$ yang ditetapkan pemerintah (Bapenda Kota Malang). Dengan menyertakan median `njop_bumi_m2` dan `njop_bangunan_m2` ke dalam **setiap baris `train.csv` dan `test.csv`** sebagai fitur prediktor numerik, model langsung mendapatkan sinyal kuantitatif mengenai daya beli dan kelas ekonomi suatu kelurahan.
- **Bukti Empiris (Studi Ablasi):** Saat fitur NJOP dicabut (*Tanpa NJOP*), akurasi $R^2$ pada data uji turun dari `0,5994` menjadi `0,5719` dan error RMSE membengkak sebesar `Rp 69,08 juta`.

### D. Kenapa Memprediksi "Harga Penawaran Rumah" (*Asking/Listing Price*), Bukan Harga Transaksi (*Deal Price*)?
1. **Ketersediaan Data di Indonesia:**
   Data harga transaksi jual-beli rumah yang sesungguhnya (*deal price* pada akta jual beli Notaris/PPAT atau BPN) bersifat tertutup dan tidak dipublikasikan secara terbuka untuk publik/peneliti. Sebaliknya, data **harga penawaran (*asking/listing price*)** dari portal properti daring (`pinhome.id`) tersedia secara terbuka dalam jumlah besar (`20.663` data mentah $\rightarrow$ `12.799` listing unik) lengkap dengan atribut fisik dan kelurahan di seluruh Kota Malang.
2. **Kebutuhan Nyata Pengguna di Lapangan:**
   Baik calon penjual yang hendak memasang iklan rumah, calon pembeli yang sedang mencari rumah, maupun agen properti membutuhkan **patokan harga pembuka (harga pasar penawaran yang wajar)** sebelum proses tawar-menawar dimulai. Selama ini penentuan harga penawaran sering kali subjektif (mengira-ngira sendiri) sehingga berisiko kemahalan (*overpriced*, rumah tidak laku) atau kemurahan (*underpriced*).
3. **Ketepatan & Kejujuran Metodologis:**
   Banyak penelitian terdahulu menggunakan data *scraping* situs iklan properti tetapi menyebutnya secara umum sebagai "harga rumah" seolah-olah itu harga transaksi final. Dengan menyebutkan **"Harga Penawaran Rumah"** secara spesifik pada judul, rumusan masalah, dan batasan penelitian, Tugas Akhir ini memiliki validitas ilmiah yang jujur: model memprediksi ekspektasi harga pasar penawaran berdasarkan spesifikasi fisik + lokasi + NJOP, dan disajikan melalui aplikasi web **Aksara** sebagai acuan estimasi awal (bukan pengganti *appraisal* resmi).

---

## 1. Gambaran Besar: Bagaimana Sistem Ini Bekerja?

Secara sederhana, proyek ini mengubah **data mentah hasil scraping listing rumah + data NJOP** menjadi **model prediksi harga rumah** yang bisa dipakai langsung di website dan dilengkapi **penjelasan SHAP** (mengapa harganya sekian).

Alurnya sengaja dipisah menjadi tahap-tahap kecil (`01` sampai `08`) agar **rapi, bisa diulang (*reproducible*), dan bebas *data leakage*** (data uji tidak pernah "mengintip" statistik data latih):

```text
data/raw/ (Data Mentah)
   │
   ▼  01_standardize.py     -> rapikan format harga, luas, kecamatan/kelurahan
   ▼  02_njop_merge.py      -> gabungkan NJOP bumi & bangunan per kelurahan
   ▼  03_dedup_split.py     -> hapus duplikat, lalu bagi Train (80%) & Test (20%) + 5 Fold CV
   │
   ├─────────────────────────────────────────┐
   ▼                                         ▼
data/processed/train.csv (10.239 baris)   data/processed/test.csv (2.560 baris)
   │  (HANYA train.csv yang boleh            │  (DIKUNCI: hanya dipakai di akhir
   │   dipelajari untuk EDA, IQR,            │   untuk menguji performa model)
   │   imputasi, encoding, & tuning)         │
   ▼                                         │
04_eda.ipynb        -> eksplorasi & grafik   │
preprocess.py       -> fit aturan di Train   │
05_baseline.py      -> uji model awal        │
06_tuning.py        -> cari parameter terbaik│
                       (BO vs Random Search) │
   │                                         │
   ▼                                         ▼
models/best_bo_lgbm.joblib ────────► 07_evaluate.py (evaluasi Test, ablasi NJOP, analisis error)
                                 └─► 08_shap.py     (interpretasi fitur penentu harga)
                                 └─► app/main.py    (API FastAPI -> Website/aksara)
```

---

## 2. Penjelasan Pipeline Tahap demi Tahap (`01`–`08`)

Semua skrip berada di `Model/src/` dan membaca pengaturan terpusat dari `Model/config.yaml`.

### Tahap 01 — `src/01_standardize.py` (Standardisasi & Filter Wilayah)
- **Tugas:** Membaca data scraping mentah (`data/raw/data_mentah_rumah_malang.csv`), mengubah teks harga (mis. `"Rp 1,5 Miliar"`) dan luas (mis. `"LT 1.000 m²"`) menjadi angka, memfilter hanya wilayah Kota Malang (5 kecamatan: Lowokwaru, Blimbing, Kedungkandang, Sukun, Klojen), memulihkan nama kelurahan kosong dari judul listing bila cocok, dan mengekstrak jumlah lantai dari judul.
- **Output utama:** `data/interim/listing_standardized.csv`

### Tahap 02 — `src/02_njop_merge.py` (Agregasi & Gabung Data NJOP)
- **Tugas:** Membaca sheet NJOP dari `data/raw/Data_NJOP_Wilayah_Malang_Kota.xlsx`, menghitung nilai **median** `njop_bumi_m2` dan `njop_bangunan_m2` per kelurahan, lalu menggabungkannya (*left join*) ke data listing. Kelurahan `Kotalama` tidak ada di file NJOP sehingga nilainya `NaN` (ditangani otomatis oleh LightGBM).
- **Output utama:** `data/interim/listing_clean.csv` (18.532 baris) dan `data/interim/njop_per_kelurahan.csv`.

### Tahap 03 — `src/03_dedup_split.py` (Deduplikasi & Pembagian Train/Test)
- **Tugas:**
  1. Menghapus listing duplikat berdasarkan 6 kunci (`harga`, `luas_tanah_m2`, `luas_bangunan_m2`, `kelurahan`, `jumlah_kamar_tidur`, `jumlah_kamar_mandi`) dengan mempertahankan `id_listing` terkecil.
  2. Membagi data secara **stratified 80:20** berdasarkan `kecamatan × kuantil_harga` agar proporsi wilayah dan segmen harga di Train dan Test seimbang.
  3. Membentuk 5 **Fold Cross-Validation** (`fold` 0–4) **hanya dari data Train**, lalu menguncinya di `train.csv` agar Baseline, Random Search, dan Bayesian Optimization diuji di lipatan yang persis sama.
- **Output utama:** `data/processed/train.csv` (10.239 baris), `data/processed/test.csv` (2.560 baris), dan `data/processed/split_indices.csv`.

### Tahap 04 — `src/04_eda.ipynb` (Exploratory Data Analysis)
- **Tugas:** Menganalisis **hanya `train.csv`** (tidak menyentuh `test.csv`) untuk menentukan strategi preprocessing:
  - Cek persentase missing value (`jumlah_lantai` kosong 76,14% → dibuang karena > 30%).
  - Cek distribusi `harga` (sangat miring ke kanan, skewness 5,99 → transformasi `log1p(harga)`).
  - Simulasi pembuangan outlier IQR pada skala asli (membuang 11,91% data termasuk rumah mewah yang wajar) vs skala log (membuang 2,69% data tidak wajar).
- **Output utama:** 6 grafik EDA di `results/eda/*.png` dan 3 tabel simulasi di `results/eda/*.csv`.

### Modul `src/preprocess.py` (`HousePreprocessor`)
- **Tugas:** Menerapkan seluruh aturan preprocessing secara **anti-leakage**:
  - `fit(train)` mempelajari median, modus, mapping kategori (`kecamatan`, `kelurahan`), tabel NJOP per kelurahan, dan batas outlier IQR **hanya dari data latih**.
  - `fit_transform_train(train)` membuang outlier IQR (hanya pada data latih → tersisa 9.964 baris dari 10.239) dan mengubah target menjadi `log1p(harga)`.
  - `transform(df)` dipakai untuk data validasi, data uji (`test.csv`), dan input user dari website **tanpa pernah membuang baris** dan otomatis mengisi `njop_bumi_m2` & `njop_bangunan_m2` berdasarkan kelurahan.
- **Output utama (jika dijalankan langsung):** `results/preprocess_ringkasan.csv` dan `results/preprocess_jumlah_data.csv`.

### Modul `src/modeling.py`
- **Tugas:** Fungsi bersama untuk menghitung metrik evaluasi (`rmse_rp`, `mae_rp`, `mape_pct`, `r2_rp`, `rmse_log`, `r2_log`), menjalankan 5-Fold CV yang memanggil `HousePreprocessor` di tiap fold agar tidak bocor, melatih model penuh, serta menyimpan/memuat bundel model + preprocessor (`.joblib`).

### Tahap 05 — `src/05_baseline.py` (Model Baseline)
- **Tugas:** Menguji 3 model pembanding awal pada 5-Fold CV dan Test Set sebelum tuning:
  1. `Dummy (Median)` — tebakan konstan nilai median.
  2. `Ridge Regression` — model linear klasik (dengan `log1p` pada fitur numerik agar tidak meledak di outlier).
  3. `LightGBM Default` — LightGBM dengan hyperparameter bawaan.
- **Output utama:** `models/baseline_lgbm.joblib`, `results/baseline_cv.csv`, `results/baseline_test.csv`.

### Tahap 06 — `src/06_tuning.py` (Optimasi Hyperparameter: Random Search vs Bayesian Optimization)
- **Tugas:** Mencari kombinasi hyperparameter terbaik LightGBM (`learning_rate`, `num_leaves`, `max_depth`, `min_child_samples`, `subsample`, `colsample_bytree`, `reg_alpha`, `reg_lambda`) dengan Optuna pada 5-Fold CV yang sama:
  - `RS`: `RandomSampler` (acak).
  - `BO`: `TPESampler` (Bayesian Optimization — belajar dari trial sebelumnya).
  - Menyimpan model terbaik masing-masing metode setelah dilatih ulang di seluruh data latih.
- **Output utama:** `models/best_bo_lgbm.joblib`, `models/best_rs_lgbm.joblib`, `results/tuning_trials.csv`, `results/tuning_summary.csv`, `results/tuning_best_params.json`.

### Tahap 07 — `src/07_evaluate.py` (Evaluasi Akhir, Ablasi NJOP & Analisis Error)
- **Tugas:**
  1. Membandingkan performa `LightGBM Default`, `LightGBM + Random Search`, dan `LightGBM + Bayesian Opt` pada `test.csv`.
  2. **Studi Ablasi NJOP:** membandingkan model BO dengan fitur NJOP (`use_njop=True`) vs tanpa fitur NJOP (`use_njop=False`) untuk membuktikan kontribusi data NJOP.
  3. **Analisis Error:** memecah error (RMSE, MAE, MAPE, R²) per `kecamatan` dan per segmen harga (`kuantil_harga` Q1–Q5).
  4. Membuat grafik konvergensi tuning, scatter aktual vs prediksi, dan grafik error per segmen.
- **Output utama:** `results/evaluasi_test_utama.csv`, `results/ablasi_njop.csv`, `results/error_per_*.csv`, dan `results/evaluasi/*.png`.

### Tahap 08 — `src/08_shap.py` (Interpretabilitas Model dengan SHAP)
- **Tugas:** Menjelaskan bagaimana model `best_bo_lgbm.joblib` mengambil keputusan menggunakan `shap.TreeExplainer` pada seluruh 2.560 data uji:
  - Seberapa besar pengaruh tiap fitur secara global (`luas_tanah_m2`, `luas_bangunan_m2`, `jumlah_kamar_mandi`, `kelurahan`, dll.).
  - Bagaimana pengaruh nilai fitur (tinggi/rendah) mendorong harga naik atau turun, serta contoh penjelasan lokal (waterfall) untuk rumah murah, menengah, dan mewah.
- **Output utama:** `results/shap_importance.csv` dan 4 grafik di `results/shap/*.png`.

---

## 3. Kenapa Banyak File CSV? (Kamus Lengkap Semua File)

File CSV di proyek ini bukan file duplikat yang membingungkan, melainkan **jejak audit dan bahan tabel laporan Skripsi (Bab 3 & Bab 4)** yang sengaja dipisahkan menurut foldernya:

### A. `data/raw/` — Data Mentah Asli *(JANGAN DIUBAH)*
| File | Isi & Fungsi |
|---|---|
| `data_mentah_rumah_malang.csv` | Hasil scraping asli dari pinhome.id. |
| `Data_NJOP_Wilayah_Malang_Kota.xlsx` | Data referensi NJOP bumi & bangunan per kelurahan di Kota Malang. |

### B. `data/interim/` — Data Antara (Tahap 01–03)
| File | Dihasilkan oleh | Isi & Fungsi |
|---|---|---|
| `listing_standardized.csv` | `01_standardize.py` | Data listing setelah format angka & wilayah dirapikan. |
| `njop_per_kelurahan.csv` | `02_njop_merge.py` | Tabel agregasi median NJOP per kelurahan (56 kelurahan). |
| `listing_clean.csv` | `02_njop_merge.py` | Listing bersih yang sudah digabung dengan NJOP (18.532 baris). |
| `listing_dedup.csv` | `03_dedup_split.py` | Listing setelah duplikat dihapus (12.799 baris unik). |
| `log_jumlah_data.csv` | `01`–`03` | Catatan jumlah baris yang lolos/terbuang di tiap langkah pembersihan. |

### C. `data/processed/` — Data Final Siap Pakai
| File | Dihasilkan oleh | Isi & Fungsi |
|---|---|---|
| `train.csv` | `03_dedup_split.py` | **80% data (10.239 baris)** untuk EDA, preprocessing, CV, dan training. Sudah memiliki kolom `fold` (0–4). |
| `test.csv` | `03_dedup_split.py` | **20% data (2.560 baris)** yang dikunci untuk evaluasi akhir. |
| `split_indices.csv` | `03_dedup_split.py` | Daftar `id_listing` beserta label split (`train`/`test`) dan `fold` untuk audit reproduksibilitas. |

### D. `models/` — Model Terlatih (Siap Dipakai Website)
| File | Dihasilkan oleh | Isi & Fungsi |
|---|---|---|
| `baseline_lgbm.joblib` | `05_baseline.py` | Bundel `HousePreprocessor` + model LightGBM Default. |
| `best_rs_lgbm.joblib` | `06_tuning.py` | Bundel `HousePreprocessor` + model terbaik Random Search. |
| `best_bo_lgbm.joblib` | `06_tuning.py` | Bundel `HousePreprocessor` + model terbaik Bayesian Optimization (**dipakai oleh website**). |

### E. `results/` — Tabel & Grafik Siap Masuk Bab 3 & Bab 4
Semua file di sini adalah **laporan hasil** agar Anda tidak perlu menyalin angka dari terminal secara manual:

| Kelompok / File | Isi & Kegunaan untuk Skripsi |
|---|---|
| **Audit Data & Split** | |
| `tabel_jumlah_data.csv` | Ringkasan penyusutan jumlah data dari mentah → bersih → dedup → train/test (Tabel Bab 3/4). |
| `dedup_ringkasan.csv`, `dedup_ukuran_grup.csv`, `dedup_grup_terbesar.csv` | Statistik berapa banyak listing duplikat yang ditemukan dan dihapus. |
| `split_distribusi_kecamatan.csv`, `split_distribusi_kuantil_harga.csv`, `split_strata.csv`, `split_strata_digabung.csv` | Bukti bahwa pembagian Train & Test seimbang di semua kecamatan dan rentang harga. |
| **EDA (`results/eda/`)** | |
| `missing_train.csv` | Persentase data kosong tiap kolom + keputusan penanganannya. |
| `simulasi_iqr_total.csv`, `simulasi_iqr_per_kolom.csv` | Perbandingan dampak filter outlier IQR skala asli vs log. |
| `01_distribusi_harga.png` s.d. `06_korelasi.png` | 6 grafik EDA (distribusi harga, scatter luas vs harga, simulasi IQR, harga/m², distribusi wilayah, heatmap korelasi). |
| **Preprocessing** | |
| `preprocess_ringkasan.csv`, `preprocess_jumlah_data.csv` | Ringkasan median, batas IQR, jumlah kategori, dan jumlah baris train sebelum/sesudah IQR (9.964 baris). |
| **Baseline & Tuning** | |
| `baseline_cv.csv`, `baseline_lgbm_folds.csv`, `baseline_test.csv` | Skor CV (per fold & rata-rata) dan Test untuk Dummy, Ridge, dan LightGBM Default. |
| `tuning_trials.csv` | Catatan setiap trial tuning (parameter yang dicoba + skor CV) untuk membuat kurva konvergensi. |
| `tuning_summary.csv` | Ringkasan hasil terbaik per metode (`RS`/`BO`) dan per `seed`. |
| `tuning_best_params.json` | Konfigurasi hyperparameter terbaik yang terpilih untuk RS dan BO. |
| **Evaluasi Akhir (`results/` & `results/evaluasi/`)** | |
| `evaluasi_test_utama.csv` | Tabel perbandingan final: LightGBM Default vs Random Search vs Bayesian Optimization di Test Set. |
| `evaluasi_multiseed.csv` | Rata-rata ± standar deviasi performa antar seed (untuk melihat stabilitas BO vs RS). |
| `ablasi_njop.csv` | Tabel pembuktian dampak fitur NJOP (Dengan NJOP vs Tanpa NJOP). |
| `error_per_kecamatan.csv`, `error_per_kuantil.csv` | Detail RMSE, MAE, MAPE, R² per kecamatan dan per segmen harga (Q1–Q5). |
| `prediksi_test_bo.csv` | Prediksi harga vs harga aktual untuk seluruh 2.560 rumah di Test Set. |
| `evaluasi/01_konvergensi_tuning.png`, `02_aktual_vs_prediksi.png`, `03_error_per_segmen.png` | 3 grafik evaluasi model untuk Bab 4. |
| **Interpretabilitas SHAP (`results/` & `results/shap/`)** | |
| `shap_importance.csv` | Peringkat dan persentase kontribusi masing-masing fitur terhadap prediksi harga. |
| `shap/01_shap_bar.png` s.d. `04_shap_waterfall_contoh.png` | 4 grafik SHAP (bar importance, beeswarm, dependence plot, dan contoh waterfall lokal). |

---

## 4. Integrasi Backend (`Model/app`) & Website (`Website/aksara`)

Website utama Anda ada di `/Users/farandsyaaah/Desktop/Farand/Skripsi/Website/aksara` (Next.js 14 + Tailwind CSS).

Cara kerjanya saat terhubung:
1. User mengisi spesifikasi rumah di form `Estimator.tsx` pada website `aksara`.
2. Website mengirim `POST /api/predict` ke `Website/aksara/app/api/predict/route.ts`.
3. Karena `Website/aksara/.env.local` berisi `BACKEND_URL=http://127.0.0.1:8000`, Next.js meneruskan request tersebut ke backend Python FastAPI (`Model/app/main.py`).
4. FastAPI memuat `models/best_bo_lgbm.joblib`, mengisi NJOP kelurahan secara otomatis lewat `HousePreprocessor.transform()`, memprediksi harga dalam Rupiah (`estimasi_harga`), menghitung kontribusi SHAP lokal, dan mengembalikan hasilnya ke website.

*(Catatan: `Model/app/static/index.html` adalah UI bawaan FastAPI jika diakses langsung di `http://127.0.0.1:8000` untuk testing cepat tanpa Next.js).*

---

## 5. Cara Menjalankan (Setup, Pipeline, Tuning Penuh, Web, Tes)

Semua perintah Python dijalankan dari folder `Model/`:

```bash
cd /Users/farandsyaaah/Desktop/Farand/Skripsi/Model
```

### A. Setup Awal (Jika di mesin baru)
```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
brew install libomp          # wajib untuk LightGBM di macOS Apple Silicon
```

### B. Menjalankan Pipeline Data & Pemodelan
```bash
.venv/bin/python src/01_standardize.py     # -> data/interim/listing_standardized.csv
.venv/bin/python src/02_njop_merge.py      # -> data/interim/listing_clean.csv
.venv/bin/python src/03_dedup_split.py     # -> data/processed/train.csv, test.csv
.venv/bin/python src/preprocess.py         # -> results/preprocess_*.csv
.venv/bin/python src/05_baseline.py        # -> models/baseline_lgbm.joblib, results/baseline_*.csv
.venv/bin/python src/06_tuning.py --smoke  # uji cepat (5 trial x 1 seed)
```

### C. Menjalankan Tuning Penuh (Untuk Hasil Akhir Sidang / Bab 4)
```bash
.venv/bin/python src/06_tuning.py && .venv/bin/python src/07_evaluate.py && .venv/bin/python src/08_shap.py
```
*(Menjalankan 100 trial × 5 seed untuk RS dan BO sesuai `config.yaml`, lalu memperbarui seluruh tabel evaluasi, ablasi NJOP, dan grafik SHAP).*

### D. Menjalankan Tes Otomatis
```bash
.venv/bin/python -m pytest -v
```

### E. Menjalankan Website (`Model/app` + `Website/aksara`)
Buka 2 terminal terpisah:
- **Terminal 1 (Backend Model FastAPI):**
  ```bash
  cd /Users/farandsyaaah/Desktop/Farand/Skripsi/Model
  .venv/bin/uvicorn app.main:app --reload --port 8000
  ```
- **Terminal 2 (Frontend Next.js `aksara`):**
  ```bash
  cd /Users/farandsyaaah/Desktop/Farand/Skripsi/Website/aksara
  npm run dev
  ```
  Lalu buka `http://localhost:3000` di browser.

---

## 6. Keputusan Metodologi & Keterbatasan (Untuk Bab 3 & Bab 4)

Beberapa hal yang perlu dicatat dan dikonfirmasi saat menyusun naskah laporan:

| Kode | Keputusan / Temuan | Catatan untuk Naskah |
|---|---|---|
| Bug luas | `"LT 1.000 m²"` sebelumnya terbaca `1,0` → diperbaiki menjadi `1.000 m²` (6 listing terdampak). | Sudah diperbaiki di `01_standardize.py`. |
| D1 | Hanya menggunakan 1 sumber data (`pinhome.id`, scraping `2026-10-23`). | Sesuaikan Bab 2/3 proposal jika sebelumnya menyebut multi-sumber. |
| D3 | `jumlah_lantai` diekstrak dari judul (1.372 terisi), namun missing di train tetap `76,14%` (> 30%). | Dibuang sesuai aturan threshold > 30%. |
| D4 & D7 | NJOP bumi & bangunan per kelurahan (median dari 2–4 sampel); `Kotalama` tidak punya NJOP (`NaN`). | LightGBM menangani `NaN` secara native; dibuktikan lewat `ablasi_njop.csv`. |
| IQR Mode | `iqr_mode: log` di `config.yaml` membuang `2,69%` data train (275 baris), lebih aman daripada skala asli (`11,91%`) yang ikut membuang rumah mewah wajar. | Jelaskan alasan penggunaan IQR skala log pada Bab 3. |
| Dedup | 6 kunci (`harga`, `luas_tanah_m2`, `luas_bangunan_m2`, `kelurahan`, `jumlah_kamar_tidur`, `jumlah_kamar_mandi`), mempertahankan `id_listing` terkecil. | Menghasilkan 12.799 listing unik dari 18.532. |
| Keterbatasan | Harga berupa *harga penawaran* (bukan harga transaksi), NJOP konstan dalam satu kelurahan, belum ada fitur fasilitas rumah atau jarak/aksesibilitas. | Dicantumkan di subbab Keterbatasan Penelitian. |
