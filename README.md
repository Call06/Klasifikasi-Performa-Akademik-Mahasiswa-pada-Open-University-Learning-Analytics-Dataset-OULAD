# Klasifikasi Dini Performa Akademik Mahasiswa pada Open University Learning Analytics Dataset (OULAD) Menggunakan Random Forest dan Apache Spark MLlib

## Deskripsi Proyek

Proyek ini merupakan implementasi **Big Data Analytics** dan **Machine Learning** terdistribusi untuk mengklasifikasikan performa akademik mahasiswa **sejak awal masa perkuliahan** menggunakan **Open University Learning Analytics Dataset (OULAD)**.

Fokus utama bukan memprediksi nilai akhir, melainkan mendeteksi lebih awal mahasiswa yang berpotensi mengalami kegagalan atau pengunduran diri. Model Random Forest dari Apache Spark MLlib mengklasifikasikan setiap enrollment ke dalam dua kategori:

- **Success:** `Pass` atau `Distinction`.
- **At-Risk:** `Fail` atau `Withdrawn`.

Skenario utama memakai fitur yang hanya diamati sampai **hari ke-60**. Dataset **hari ke-30** dan **hari ke-120** dipakai sebagai pembanding, sedangkan dataset *full course* menjadi batas atas. Pemrosesan berjalan di atas **Hadoop HDFS** dan **Apache Spark** dengan **Spark SQL** untuk analisis agregat serta **Spark MLlib** untuk pelatihan model.

### Tujuan Penelitian

1. Melakukan eksplorasi dan analisis karakteristik tujuh tabel OULAD secara terdistribusi.
2. Mengidentifikasi distribusi `final_result` dan label biner At-Risk pada batas hari 30, 60, dan 120.
3. Membangun dataset klasifikasi dini tanpa kebocoran data pasca-cutoff.
4. Melatih model Random Forest Spark MLlib pada skenario utama hari ke-60.
5. Membandingkan kinerja model pada cutoff hari ke-30, ke-60, ke-120, dan *full course*.
6. Mengevaluasi pengaruh **class weight** terhadap kemampuan model mendeteksi kelas At-Risk.
7. Melakukan **threshold tuning** untuk memperoleh keseimbangan precision dan recall kelas At-Risk.
8. Menganalisis dataset model menggunakan **minimal 3 query Spark SQL** (distribusi label, profil modul, dan mahasiswa berisiko).
9. Mengukur **skalabilitas dan waktu eksekusi** pada data latih yang digandakan `1x`, `5x`, dan `10x`.
10. Menyimpan hasil prediksi dan ringkasan evaluasi dalam format **JSON/CSV lokal** sebagai pengganti MongoDB sesuai ruang lingkup proyek ini.
11. Menyajikan hasil eksperimen melalui visualisasi dan menyiapkan artefak tabel untuk penulisan artikel.

## Teknologi yang Digunakan

| Teknologi | Kegunaan |
|---|---|
| Python | Bahasa pemrograman |
| Apache Spark 3.5.6 | Distributed Data Processing |
| Spark MLlib | Machine Learning |
| Hadoop HDFS 3.2.1 | Distributed Storage |
| Docker & Docker Compose | Containerization |
| NumPy | Komputasi numerik |
| Pandas | Pengolahan dan ekspor data |
| Matplotlib | Visualisasi hasil eksperimen |
| Seaborn | Styling grafik |
| Random Forest | Algoritma klasifikasi |

MongoDB tidak digunakan. Sesuai keputusan eksperimen, hasil disimpan di HDFS dan diekspor ke folder `outputs/` yang di-mount langsung ke host.

## Dataset

Dataset yang digunakan adalah **Open University Learning Analytics Dataset (OULAD)** dari The Open University, United Kingdom.

| Dataset | Deskripsi |
|---|---|
| `studentInfo.csv` | Data demografis dan `final_result` mahasiswa |
| `studentRegistration.csv` | Tanggal registrasi dan pengunduran diri |
| `courses.csv` | Modul, presentasi, dan durasi perkuliahan |
| `assessments.csv` | Metadata TMA, CMA, dan Exam |
| `studentAssessment.csv` | Nilai dan tanggal pengumpulan asesmen |
| `vle.csv` | Metadata materi dan tipe aktivitas VLE |
| `studentVle.csv` | Log klik harian mahasiswa pada VLE |

Ketujuh file disimpan di direktori `data/raw/` dan diunggah ke `/oulad/raw` di HDFS.

Target klasifikasi:

| Kelas | Label | Anggota `final_result` |
|---|---|---|
| Success | 0 | `Pass`, `Distinction` |
| At-Risk | 1 | `Fail`, `Withdrawn` |

## Struktur Direktori

```text
BigData/
│
├── config/hadoop/
│   ├── core-site.xml
│   └── hdfs-site.xml
│
├── data/raw/                                       # 7 CSV mentah OULAD
│
├── outputs/
│   ├── early/                                      # CSV/JSON hasil E01-E11
│   │   ├── predictions.json
│   │   ├── predictions.csv
│   │   ├── evaluation_summary.json
│   │   ├── article_data.json                       # data terkonsolidasi untuk artikel
│   │   ├── article_tables.md                       # tabel siap pakai
│   │   ├── 01_exploration.json
│   │   ├── 01_table_summary.csv
│   │   ├── 02_understanding.json
│   │   ├── 02_binary_distribution.csv
│   │   ├── 02_module_summary.csv
│   │   ├── 02_cutoff_signal.csv
│   │   ├── 02b_data_quality.csv
│   │   ├── 02b_correlation.csv
│   │   ├── 02b_summary.json
│   │   ├── 03_dataset_manifest.json
│   │   ├── 03_dataset_summary.csv
│   │   ├── 04_q1_label_distribution.csv
│   │   ├── 04_q2_module_profile.csv
│   │   ├── 04_q3_at_risk_students.csv
│   │   ├── 05_baseline.json
│   │   ├── 05_baseline_metrics.csv
│   │   ├── 05_cutoff_comparison.csv
│   │   ├── 06_class_weight_comparison.csv
│   │   ├── 06_weight_choice.json
│   │   ├── 07_threshold_sweep.csv
│   │   ├── 07_test_metrics.csv
│   │   ├── 07_confusion_tuned.csv
│   │   ├── 07_final_model.json
│   │   ├── 08_scalability.csv
│   │   ├── 08_scalability.json
│   │   ├── 09_module_error.csv
│   │   └── visualizations/                         # grafik PNG 300 DPI
│   │       ├── 01_cutoff_tradeoff.png
│   │       ├── 02_class_weight.png
│   │       ├── 03_threshold_sweep.png
│   │       ├── 04_confusion_matrix.png
│   │       ├── 05_feature_importance.png
│   │       ├── 06_scalability.png
│   │       ├── 07_label_by_cutoff.png
│   │       ├── 08_module_risk.png
│   │       └── 09_correlation_heatmap.png
│   ├── logs/                                       # log spark-submit
│   └── visualizations/
│
├── scripts/
│   └── run_early.ps1                               # orkestrasi E01-E11
│
├── src/
│   ├── oulad_common.py                             # skema, fitur, evaluasi umum
│   ├── early_common.py                             # split, fingerprint, metrik biner
│   ├── early_01_explore.py                         # Step 1
│   ├── early_02_understand.py                      # Step 2
│   ├── early_02b_eda_local.py                      # Step 2b
│   ├── early_03_prepare.py                         # Step 3
│   ├── early_04_spark_sql.py                       # Step 3b
│   ├── early_05_train.py                           # Step 4
│   ├── early_06_class_weight.py                    # Step 5
│   ├── early_07_threshold.py                       # Step 6
│   ├── early_08_scalability.py                     # Step 6b
│   ├── early_09_predict_export.py                  # Step 7-8
│   ├── early_10_visualize.py                       # Step 9
│   └── early_11_verify.py                          # Step 11
│
├── docker-compose.yml
├── Dockerfile.spark
├── requirements.txt
└── README.md
```

> **Catatan mount volume:** folder `outputs/` di-mount ke container `spark-master` sebagai `/app/outputs`. Setiap skrip Spark dapat menulis CSV dan JSON langsung ke host tanpa `docker cp`. Folder `src/` di-mount sebagai `/app/src`, sehingga semua `spark-submit` memakai path `/app/src/...`.

## Persyaratan Sistem

Sebelum menjalankan proyek, pastikan perangkat sudah memiliki:

- Windows 10/11 atau sistem operasi yang mendukung Docker.
- Docker Desktop.
- Docker Compose.
- Git.
- Python 3.
- Koneksi internet untuk instalasi dependency.

Pastikan Docker Desktop sudah berjalan sebelum menjalankan perintah Docker Compose.

## Instalasi dan Persiapan

### 1. Clone Repository

```bash
git clone <URL_REPOSITORY>
```

Masuk ke direktori proyek:

```bash
cd BigData
```

### 2. Instalasi Dependency Python

```bash
python -m pip install -r requirements.txt
```

Dependency yang digunakan:

```text
pyspark==3.5.6
numpy==1.24.4
pandas==2.0.3
matplotlib==3.11.2
seaborn==0.13.0
```

### 3. Menjalankan Docker Compose

Jalankan seluruh service:

```bash
docker compose up -d
```

Periksa status container:

```bash
docker compose ps
```

Service yang digunakan:

| Service | Fungsi | Port |
|---|---|---|
| namenode | Hadoop NameNode | 9870 |
| datanode | Hadoop DataNode | 9864 |
| spark-master | Spark Master | 8080 / 7077 |
| spark-worker | Spark Worker | 8081 |

Dashboard dapat diakses melalui browser:

- Hadoop NameNode: http://localhost:9870
- Hadoop DataNode: http://localhost:9864
- Spark Master: http://localhost:8080
- Spark Worker: http://localhost:8081

Verifikasi seluruh service:

```bash
docker compose ps
```

## Alur Eksperimen

Eksperimen dijalankan bertahap dalam **dua lingkungan** yang berbeda:

| Lingkungan | Tahap | Alasan |
|---|---|---|
| **Apache Spark + HDFS (Docker)** | Step 1, 2, 3–3b, 4–8 | Pemrosesan data terdistribusi — inti mata kuliah Big Data |
| **Lokal (Python + Pandas + Matplotlib)** | Step 2b, 9, 10, 11 | EDA, visualisasi, dan verifikasi artefak |

**Catatan urutan:** Step 1 dan 2 hanya menampilkan hasil ke console (tidak menyimpan file), sehingga **Step 2b tidak bergantung padanya**. EDA membaca langsung dari `data/raw/` — file CSV yang sama dengan yang di-upload ke HDFS — sehingga hasilnya konsisten. Step 2b dapat dijalankan kapan saja, bahkan sebelum Docker dinyalakan.

### Step 1 — Data Exploration

Tahap pertama bertujuat untuk mengeksplorasi tujuh dataset CSV yang digunakan dalam penelitian.

**1. Membuat direktori HDFS**

```bash
docker compose exec -T namenode hdfs dfs -mkdir -p /oulad/raw /oulad/processed /oulad/results /oulad/models
```

**2. Upload dataset ke HDFS**

```bash
docker compose exec -T namenode hdfs dfs -put -f /data/raw/*.csv /oulad/raw/
```

**3. Menjalankan Data Exploration**

```bash
docker compose exec -T spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 /app/src/early_01_explore.py
```

Tahap ini menghasilkan informasi mengenai jumlah data, struktur kolom, schema, dan sampel data.

Artefak: `outputs/early/01_exploration.json` dan `outputs/early/01_table_summary.csv`.

### Step 2 — Data Understanding dan Exploratory Data Analysis

Tahap ini melakukan analisis awal mengenai distribusi `final_result`, label biner, ringkasan per modul, serta sinyal asesmen dan VLE pada cutoff 30/60/120.

```bash
docker compose exec -T spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 /app/src/early_02_understand.py
```

Artefak: `outputs/early/02_understanding.json`, `02_binary_distribution.csv`, `02_module_summary.csv`, dan `02_cutoff_signal.csv`.

### Step 2b — EDA Lokal dan Analisis Korelasi

Tahap ini melengkapi data understanding dengan Exploratory Data Analysis menggunakan **Pandas secara lokal** (tidak membutuhkan Docker/HDFS), membaca langsung dari `data/raw/`.

```bash
python src\early_02b_eda_local.py
```

Analisis yang dilakukan:

1. **Kualitas data** tujuh dataset: ringkasan tabel, missing value, duplikat, dan integritas.
2. **Analisis korelasi** Pearson setiap fitur terhadap label At-Risk.
3. **Heatmap korelasi** untuk visualisasi hubungan antar fitur.

> **Mengapa EDA lokal, bukan Spark?** Step 1–2 dan 3–8 berjalan di Spark/HDFS karena memang pemrosesan data terdistribusi. EDA dijalankan secara lokal karena membutuhkan visualisasi grafik yang tidak bisa dihasilkan oleh `spark-submit`. Keduanya membaca **file CSV yang sama** di `data/raw/`, sehingga angka yang dihasilkan identik.

Seluruh hasil disimpan di:

```text
outputs/early/
├── 02b_data_quality.csv
├── 02b_correlation.csv
├── 02b_summary.json
└── outputs/visualizations/early/09_correlation_heatmap.png
```

### Step 3 — Dataset Preparation dan Preprocessing

Tahap ini membangun empat dataset tingkat enrollment dan mengaudit kebocoran data.

| Dataset | Cutoff | Peran |
|---|---|---|
| `oulad_features_d30` | 30 | Paling dini |
| `oulad_features_d60` | 60 | **Skenario utama** |
| `oulad_features_d120` | 120 | Pembanding |
| `oulad_features_full` | Tanpa cutoff | Batas atas |

```bash
docker compose exec -T spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 /app/src/early_03_prepare.py --include_full
```

Split memakai hash `id_student` dengan `seed=42` dan rasio **64:16:20**. Fingerprint train/validation/test disimpan di `outputs/early/03_dataset_manifest.json`.

Kontrol kebocoran: hanya asesmen dengan `date_submitted <= cutoff` dan log VLE dengan `date <= cutoff` yang dipakai. Kolom `exam_score`, `exam_entries`, dan `date_unregistration` tidak digunakan.

Artefak: `03_dataset_manifest.json` dan `03_dataset_summary.csv`.

### Step 3b — Analisis Bisnis dengan Spark SQL

Tahap ini mewajibkan analisis terstruktur menggunakan **Spark SQL (`spark.sql()`)** pada dataset bersih hasil join.

Skrip `early_04_spark_sql.py`:

1. Membaca dataset dari HDFS dan mendaftarkannya sebagai temporary view.
2. Menjalankan **tiga query terpisah** dengan output tabel terminal yang jelas:

| Query | Analisis |
|---|---|
| 1 | Distribusi `final_result` dan label per cutoff. |
| 2 | Profil risiko per `code_module` dan `code_presentation` pada d60. |
| 3 | 25 mahasiswa At-Risk dengan skor asesmen dan klik terendah pada d60. |

```bash
docker compose exec -T spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 /app/src/early_04_spark_sql.py
```

Karena folder `outputs/` di-mount ke container Spark, hasil langsung tersedia di folder proyek:

```text
outputs/early/
├── 04_q1_label_distribution.csv
├── 04_q2_module_profile.csv
└── 04_q3_at_risk_students.csv
```

### Step 4 — Training Random Forest

> **SPLIT KONSTAN (berlaku untuk Step 4, 5, 6, dan 6b):**
> `64% Train : 16% Validation : 20% Test` dengan `seed = 42`.
> Seluruh skenario (Baseline, Class Weight, Threshold Optimal) dievaluasi pada **data uji 20% yang sama persis**, sehingga seluruh tabel metrik dapat dibandingkan langsung (*apple-to-apple*).
> Sebagai bukti, setiap skrip mencetak baris `TEST FINGERPRINT | rows=... | checksum=...` yang **harus identik** antar skrip.

Tahap ini membangun model Random Forest menggunakan Spark MLlib.

Pipeline MLlib: `StringIndexer` → `Imputer(median)` → `VectorAssembler` → `RandomForestClassifier`.

| Konfigurasi | Nilai |
|---|---|
| `numTrees` | 100 |
| `maxDepth` | 10 |
| `maxBins` | 32 |
| `seed` | 42 |
| Label | `label_at_risk` |

```bash
docker compose exec -T spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 /app/src/early_05_train.py
```

Skrip ini melatih baseline d60 sekaligus mengulang konfigurasi yang sama pada d30/d120/full.

Artefak: `05_baseline.json`, `05_baseline_metrics.csv`, `05_cutoff_comparison.csv`.

### Step 5 — Perbandingan Class Weight

Tahap ini membandingkan performa Random Forest tanpa Class Weight dan dengan `weightCol`.

Tujuannya adalah mengetahui pengaruh pembobotan kelas terhadap kemampuan model dalam mendeteksi enrollment At-Risk.

Metrik evaluasi:

- Accuracy.
- Precision kelas At-Risk.
- Recall kelas At-Risk.
- F1-score kelas At-Risk.
- AUC.

Pemilihan berdasarkan **At-Risk F1 pada data validasi**, bukan data uji.

```bash
docker compose exec -T spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 /app/src/early_06_class_weight.py
```

Output tambahan:

```text
outputs/early/06_class_weight_comparison.csv
outputs/early/06_weight_choice.json
```

### Step 6 — Threshold Tuning

Tahap ini mencari nilai threshold yang lebih sesuai untuk meningkatkan performa deteksi performa akademik risiko.

Memindai ambang probabilitas `0,10` sampai `0,90` dengan langkah `0,05` pada data validasi. Ambang dengan F1 At-Risk tertinggi diterapkan pada model akhir yang dilatih ulang atas data latih + validasi.

```bash
docker compose exec -T spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 /app/src/early_07_threshold.py
```

Output tambahan:

```text
outputs/early/07_threshold_sweep.csv
outputs/early/07_test_metrics.csv
outputs/early/07_confusion_tuned.csv
outputs/early/07_final_model.json
```

### Step 6b — Benchmark Skalabilitas dan Waktu Eksekusi

Tahap ini mengukur **skalabilitas** dan **waktu komputasi Spark** menggunakan `time.time()` pada tiga tahap:

| Tahap | Yang diukur |
|---|---|
| Stage 1 | Pembacaan dataset dari HDFS (`read`) |
| Stage 2 | Waktu latih `model.fit()` untuk data latih **1x, 5x, dan 10x** (penggandaan menggunakan `.union()`) |
| Stage 3 | Waktu transform/inferensi pada data uji |

Data latih di-`persist()` terlebih dahulu agar perbandingan 1x/5x/10x mencerminkan skala komputasi, bukan pembacaan ulang disk. Eksperimen dijalankan pada mode klaster `spark://spark-master:7077`.

```bash
docker compose exec -T spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 /app/src/early_08_scalability.py
```

Tabel perbandingan tersimpan di:

```text
outputs/early/08_scalability.csv
outputs/early/08_scalability.json
```

### Step 7 — Prediction Analysis + Ekspor JSON

Tahap ini menganalisis hasil prediksi model menggunakan empat kategori:

- True Positive (TP).
- True Negative (TN).
- False Positive (FP).
- False Negative (FN).

Analisis juga mencakup probabilitas At-Risk dan kesalahan prediksi per modul.

```bash
docker compose exec -T spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 /app/src/early_09_predict_export.py
```

Tahap ini juga mengekspor hasil prediksi data uji ke **format JSON**:

| Lokasi | Format | Perintah verifikasi |
|---|---|---|
| Lokal `outputs/early/predictions.json` | JSON array | `dir outputs\early` |
| Lokal `outputs/early/predictions.csv` | CSV | `dir outputs\early` |

Kolom yang diekspor: `code_module`, `code_presentation`, `id_student`, `final_result`, `actual`, `predicted`, `label`, `prediction`, `at_risk_probability`.

Seluruh prediksi data uji: **6.509 baris**.

Selain itu, tahap ini menyusun `evaluation_summary.json` yang memuat konfigurasi split, fingerprint, metrik baseline, class weight, threshold tuning, dan skalabilitas.

### Step 8 — Export Data Visualisasi + Evaluation Summary

`early_09_predict_export.py` juga menyusun `outputs/early/evaluation_summary.json` yang memuat:

- Konfigurasi split dan fingerprint data uji (bukti seluruh skenario memakai test set yang sama).
- Metrik lengkap seluruh skenario: baseline, class weight, threshold tuning, dan skalabilitas.

```bash
type outputs\early\evaluation_summary.json
```

### Step 9 — Visualisasi Hasil Eksperimen

Tahap terakhir menghasilkan grafik menggunakan Matplotlib dan Seaborn.

```bash
python src\early_10_visualize.py
```

Grafik yang dihasilkan:

| File | Visualisasi |
|---|---|
| `01_cutoff_tradeoff.png` | Akurasi dan F1 per cutoff d30/d60/d120/full |
| `02_class_weight.png` | Efek `weightCol` pada deteksi At-Risk |
| `03_threshold_sweep.png` | Sweep threshold 0,10 sampai 0,90 |
| `04_confusion_matrix.png` | Confusion matrix model akhir |
| `05_feature_importance.png` | Kepentingan fitur Random Forest |
| `06_scalability.png` | Waktu latih 1x/5x/10x |
| `07_label_by_cutoff.png` | Proporsi label per cutoff |
| `08_module_risk.png` | Profil risiko per modul |
| `09_correlation_heatmap.png` | Heatmap korelasi fitur (dari EDA lokal) |

Seluruh grafik tersimpan di:

```text
outputs/visualizations/early/
```

### Step 10 — Penyimpanan Artefak Lokal (Pengganti MongoDB)

Referensi struktur eksperimen memakai MongoDB. Sesuai ruang lingkup proyek ini, Step 10 disesuaikan menjadi ekspor artefak lokal:

```text
outputs/early/
├── predictions.json          seluruh prediksi data uji
├── evaluation_summary.json   konfigurasi + metrik seluruh skenario
├── article_data.json         data terstruktur untuk artikel
└── article_tables.md         tabel siap pakai
```

Seluruh berkas berada di folder yang di-mount ke host, sehingga dapat langsung dibaca untuk penulisan artikel.

### Step 11 — Verifikasi Pembacaan Artefak

```bash
python src\early_11_verify.py
```

Skrip memeriksa keberadaan dan isi seluruh JSON/CSV serta delapan grafik utama.

## Hasil Eksperimen

Berdasarkan eksperimen yang telah dilakukan, dataset memiliki karakteristik sebagai berikut:

| Informasi | Jumlah |
|---|---:|
| Total enrollment valid | 32.593 |
| Enrollment Success | 15.385 |
| Enrollment At-Risk | 17.208 |
| Persentase Success | 47,20% |
| Persentase At-Risk | 52,80% |

### Hasil EDA dan Analisis Korelasi

Berdasarkan `02b_summary.json` dan `02b_correlation.csv`, kualitas data tergolong baik. Beberapa temuan penting:

- Fitur korelasi terkuat terhadap At-Risk adalah `avg_assessment_score` (−0,555641), diikuti `assessments_submitted` (−0,424557), dan `active_days` (−0,14625).
- EDA lokal terhadap sampel 1.000.000 baris VLE.

### Hasil Training (Step 4)

Seluruh eksperimen (Step 4, 5, 6, 6b, dan 7) dijalankan pada split konstan **`64:16:20` (`seed=42`)** dengan bukti keterulangan:

- **`TEST FINGERPRINT`:** `rows=6.509 | checksum=35890145072`
- **Distribusi split:** Train `20.874` baris, Validation `5.210` baris, Test `6.509` baris

Hasil evaluasi model Random Forest baseline d60 pada data testing:

| Metrik | Hasil |
|---|---:|
| Accuracy | `0,8115` |
| Weighted Precision | `0,8210` |
| Weighted Recall | `0,8115` |
| Weighted F1-score | `0,8115` |
| AUC | `0,8939` |
| At-Risk Precision | `0,8786` |
| At-Risk Recall | `0,7547` |
| At-Risk F1-score | `0,8120` |

### Hasil Perbandingan Cutoff

Perbandingan model pada cutoff d30, d60, d120, dan full pada data uji yang sama (`64:16:20`, `seed=42`):

| Cutoff | Accuracy | AUC | At-Risk Recall | At-Risk F1 |
|---|---:|---:|---:|---:|
| d30 | `0,7589` | `0,8459` | `0,7125` | `0,7612` |
| d60 | `0,8115` | `0,8939` | `0,7547` | `0,8120` |
| d120 | `0,8720` | `0,9413` | `0,8345` | `0,8755` |
| Full | `0,9405` | `0,9848` | `0,9097` | `0,9429` |

### Hasil Perbandingan Class Weight (Step 5)

Perbandingan model tanpa Class Weight (Baseline) dan dengan `weightCol` pada data uji yang sama:

| Metrik | Tanpa Bobot | Berbobot |
|---|---:|---:|
| Validation At-Risk F1 | `0,7991` | `0,7932` |
| Test Accuracy | `0,8115` | `0,8109` |
| Test At-Risk Recall | `0,7547` | `0,7385` |
| Test At-Risk F1 | `0,8120` | `0,8081` |

**Interpretasi:** Model tanpa bobot dipilih karena F1 At-Risk pada data validasi lebih tinggi (0,7991 vs 0,7932).

### Hasil Evaluasi Threshold Tuning

Pemindaian *threshold* dari `0,10` hingga `0,90` pada data validasi menghasilkan ambang terbaik **`0,45`** (Validation F1 At-Risk `0,8041`).

Hasil pengujian pada data testing:

| Konfigurasi | Threshold | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Default | `0,50` | `0,8126` | `0,8827` | `0,7524` | `0,8124` |
| Tuned | `0,45` | `0,8107` | `0,8511` | `0,7866` | `0,8176` |

Confusion Matrix (`threshold = 0,45`):

| Aktual / Prediksi | Success | At-Risk |
|---|---:|---:|
| Success | 2.516 | 483 |
| At-Risk | 749 | 2.761 |

Threshold 0,45 menaikkan recall At-Risk dari 75,24% menjadi 78,66% dengan penurunan akurasi 0,19 poin persentase.

### Hasil Analisis Spark SQL (Step 3b)

Output tiga query `spark.sql()` dari `early_04_spark_sql.py`:

**Query 1 — Distribusi label per cutoff**

| final_result | label_at_risk | Jumlah |
|---|---|---|
| Distinction | 0 | 3.024 |
| Pass | 0 | 12.361 |
| Fail | 1 | 7.052 |
| Withdrawn | 1 | 10.156 |

→ Success: 15.385 (47,20%), At-Risk: 17.208 (52,80%)

**Query 2 — Profil modul (20 kombinasi teratas)**

| code_module | code_presentation | enrollments | at_risk_rate |
|---|---|---|---|
| CCC | 2014B | 1.936 | 65,75% |
| DDD | 2014B | 1.228 | 60,99% |
| DDD | 2013B | 1.303 | 60,86% |
| ... | ... | ... | ... |

Rincian lengkap: `04_q2_module_profile.csv`.

**Query 3 — Mahasiswa berisiko**

25 mahasiswa At-Risk dengan completion 0, tanpa skor asesmen, dan 0 klik pada cutoff.

Rincian lengkap: `04_q3_at_risk_students.csv`.

### Hasil Benchmark Skalabilitas (Step 6b)

Sumber angka: `outputs/early/08_scalability.csv`.

| scale_multiplier | train_rows | train_seconds | Accuracy | At-Risk F1 |
|---|---:|---:|---:|---:|
| 1x | 20.874 | 50,16 | `0,8115` | `0,8120` |
| 5x | 104.370 | 105,36 | `0,8126` | `0,8129` |
| 10x | 208.740 | 160,38 | `0,8116` | `0,8121` |

Skalanya mendekati linear: 10x data hanya membutuhkan sekitar 3,2x waktu, dengan F1 At-Risk yang tetap stabil (0,8120–0,8129).

## Penyimpanan Hasil

### 1. Hadoop HDFS (storage terdistribusi)

```text
/oulad/
├── raw/
├── processed/
│   ├── oulad_features_d30/
│   ├── oulad_features_d60/
│   ├── oulad_features_d120/
│   └── oulad_features_full/
├── models/
│   ├── early_rf_d60/
│   ├── early_rf_d60_weighted/
│   └── early_rf_d60_final/
└── results/
    └── early_prediction_sample/
```

### 2. Folder lokal `outputs/` (di-mount ke container)

```text
outputs/
├── early/
│   ├── predictions.json
│   ├── predictions.csv
│   ├── evaluation_summary.json
│   ├── article_data.json
│   ├── article_tables.md
│   ├── 01_exploration.json
│   ├── 01_table_summary.csv
│   ├── 02_understanding.json
│   ├── 02_binary_distribution.csv
│   ├── 02_module_summary.csv
│   ├── 02_cutoff_signal.csv
│   ├── 02b_data_quality.csv
│   ├── 02b_correlation.csv
│   ├── 02b_summary.json
│   ├── 03_dataset_manifest.json
│   ├── 03_dataset_summary.csv
│   ├── 04_q1_label_distribution.csv
│   ├── 04_q2_module_profile.csv
│   ├── 04_q3_at_risk_students.csv
│   ├── 05_baseline.json
│   ├── 05_cutoff_comparison.csv
│   ├── 06_class_weight_comparison.csv
│   ├── 06_weight_choice.json
│   ├── 07_threshold_sweep.csv
│   ├── 07_final_model.json
│   ├── 08_scalability.csv
│   ├── 09_module_error.csv
│   └── visualizations/
│       ├── 01_cutoff_tradeoff.png
│       ├── 02_class_weight.png
│       ├── 03_threshold_sweep.png
│       ├── 04_confusion_matrix.png
│       ├── 05_feature_importance.png
│       ├── 06_scalability.png
│       ├── 07_label_by_cutoff.png
│       ├── 08_module_risk.png
│       └── 09_correlation_heatmap.png
├── logs/
└── visualizations/
```

### 3. Artefak Lokal (Pengganti MongoDB)

```text
outputs/early/
├── predictions.json          seluruh prediksi data uji (6.509 baris)
├── evaluation_summary.json   konfigurasi + metrik seluruh skenario
├── article_data.json         data terstruktur untuk artikel
└── article_tables.md         tabel siap pakai
```

## Catatan Penting

1. Jalankan setiap tahap secara berurutan agar data yang dibutuhkan tersedia.
2. Pastikan seluruh container Docker berjalan sebelum menjalankan Spark Submit.
3. Dataset mentah tersedia di `data/raw/`.
4. `early_03_prepare.py` harus dijalankan sebelum Step 3b dan Step 4.
5. Step 2b, 9, 10, dan 11 berjalan lokal tanpa Docker.
6. Seluruh split memakai `seed=42` dan fingerprint dapat diverifikasi ulang dari `03_dataset_manifest.json`.
7. Threshold dipilih pada data validasi; data uji hanya dipakai untuk evaluasi akhir.
8. File di `outputs/` dapat di-ignore Git. Gunakan `git add -f` bila ingin menyimpan artefak sebagai bukti eksperimen.
9. Jika terjadi `permission denied` saat menulis ke `/app/outputs`, jalankan spark-submit dengan `docker compose exec -u root ...`.

## Lisensi dan Sumber Dataset

Dataset OULAD bersifat **CC BY 4.0** dan berasal dari The Open University, United Kingdom.

- [UCI Machine Learning Repository — Dataset ID 349](https://archive.ics.uci.edu/dataset/349/open+university+learning+analytics+dataset)
- [Open University KMi](https://analyse.kmi.open.ac.uk/open_dataset)