# Analisis dan Prediksi Performa Akademik Mahasiswa pada Open University Learning Analytics Dataset (OULAD) Menggunakan Random Forest dan Apache Spark MLlib

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python)
![Apache Spark](https://img.shields.io/badge/Apache-Spark-orange?logo=apachespark)
![Apache Hadoop](https://img.shields.io/badge/Apache-Hadoop-yellow?logo=apachehadoop)
![Docker](https://img.shields.io/badge/Docker-Compose-blue?logo=docker)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Random%20Forest-green)

---

## Daftar Isi

- [Deskripsi Proyek](#deskripsi-proyek)
- [Tujuan Penelitian](#tujuan-penelitian)
- [Teknologi yang Digunakan](#teknologi-yang-digunakan)
- [Layanan Docker Compose](#layanan-docker-compose)
- [Struktur Repositori](#struktur-repositori)
- [Sumber Dataset dan Ketentuan Penilaian](#sumber-dataset-dan-ketentuan-penilaian)
- [Metodologi dan Implementasi](#metodologi-dan-implementasi)
- [Instalasi dan Cara Menjalankan](#instalasi-dan-cara-menjalankan)
- [Bukti Eksekusi](#bukti-eksekusi)
- [Hasil Eksperimen](#hasil-eksperimen)
- [Visualisasi](#visualisasi)
- [Referensi](#referensi)

---

## Deskripsi Proyek

Proyek ini merupakan implementasi **Big Data Analytics** dan **Machine Learning** terdistribusi untuk menganalisis pola interaksi belajar serta memprediksi performa akademik mahasiswa pada **Open University Learning Analytics Dataset (OULAD)**.

Seluruh alur kerja, mulai dari penyimpanan data mentah, pembersihan dan penggabungan multi-tabel, agregasi jutaan baris log aktivitas *Virtual Learning Environment* (VLE), hingga pelatihan dan evaluasi model **Random Forest**, dijalankan menggunakan klaster **Hadoop HDFS** dan **Apache Spark (Spark SQL & Spark MLlib)** yang dikemas menggunakan **Docker Compose**.

Proyek ini berfokus pada analisis karakteristik akademik mahasiswa, identifikasi pola aktivitas pembelajaran, serta pembangunan model klasifikasi untuk memprediksi hasil akhir akademik dan mendeteksi mahasiswa yang berisiko mengalami kegagalan atau pengunduran diri.

## Tujuan Penelitian

1. Melakukan eksplorasi dan analisis karakteristik data akademik, demografis, serta log interaksi belajar mahasiswa pada OULAD secara terdistribusi.
2. Mengidentifikasi distribusi kategori hasil akhir (*Distinction*, *Pass*, *Fail*, *Withdrawn*) serta pola aktivitas VLE dan ketepatan pengumpulan asesmen yang memengaruhi kelulusan.
3. Membangun pipeline klasifikasi terdistribusi menggunakan algoritma **Random Forest** pada **Apache Spark MLlib** yang mengikuti ketentuan penilaian resmi The Open University (UK).
4. Mengevaluasi kontribusi kelompok fitur (*ablation study*) serta menguji skenario batas waktu (*temporal cutoff*) untuk mencegah *data leakage* pada deteksi dini mahasiswa berisiko.
5. Menangani ketidakseimbangan kelas menggunakan pembobotan kelas (`weightCol`) serta mengoptimalkan parameter model melalui *hyperparameter tuning* (`TrainValidationSplit`).
6. Mengukur skalabilitas waktu pemrosesan klaster Spark pada berbagai ukuran data serta menyajikan hasil analisis dan evaluasi melalui visualisasi.

## Teknologi yang Digunakan

| Kategori | Teknologi |
| :--- | :--- |
| Bahasa Pemrograman | Python |
| Distributed Storage | Hadoop HDFS (`hdfs://namenode:9000`) |
| Distributed Processing | Apache Spark |
| Data Processing | Spark SQL, DataFrame API |
| Machine Learning | Spark MLlib (`RandomForestClassifier`) |
| Containerization | Docker, Docker Compose |
| Pengolahan Data | NumPy, Pandas |
| Visualisasi Data | Matplotlib, Seaborn |

## Layanan Docker Compose

Berikut merupakan layanan yang digunakan dalam klaster beserta alamat Web UI untuk monitoring.

| Layanan | Peran | Port Web UI |
| :--- | :--- | :--- |
| `namenode` | Hadoop HDFS NameNode untuk manajemen metadata dan direktori. | [http://localhost:9870](http://localhost:9870) |
| `datanode` | Hadoop HDFS DataNode untuk penyimpanan blok data. | [http://localhost:9864](http://localhost:9864) |
| `spark-master` | Spark Master sebagai koordinator klaster dan penjadwalan *job*. | [http://localhost:8080](http://localhost:8080) |
| `spark-worker` | Spark Worker sebagai eksekutor pemrosesan terdistribusi. | [http://localhost:8081](http://localhost:8081) |

## Struktur Repositori

```text
OULAD-Academic-Performance/
│
├── config/
│   └── hadoop/
│       ├── core-site.xml
│       └── hdfs-site.xml
│
├── data/
│   └── raw/                            # 7 file CSV mentah OULAD
│
├── docs/
│   ├── artikel.md                      # Draf artikel ilmiah (Bahasa Indonesia)
│   ├── presentasi.md                   # Kerangka slide dan skenario demo
│   └── kontribusi.md                   # Tabel kontribusi anggota
│
├── outputs/
│   ├── analysis/                       # Ringkasan hasil evaluasi (CSV)
│   ├── logs/                           # Log eksekusi setiap spark-submit
│   ├── screenshots/                    # Bukti HDFS dan Spark UI
│   └── visualizations/                 # Grafik hasil analisis (PNG 300 DPI)
│
├── scripts/
│   └── run_all.ps1                     # Orkestrasi seluruh pipeline
│
├── src/
│   ├── oulad_common.py                 # Skema, pembaca HDFS, feature engineering, evaluasi
│   ├── smoke_test_pipeline.py          # Uji cepat pipeline MLlib
│   ├── 01_data_exploration.py          # Pembacaan data dan inspeksi skema
│   ├── 02_data_understanding.py        # Analisis eksploratif dengan Spark SQL
│   ├── 03_prepare_dataset.py           # Join multi-tabel dan rekayasa fitur
│   ├── 04_train_random_forest.py       # Pipeline Random Forest Spark MLlib
│   ├── 05_experiment_scenarios.py      # Eksperimen fitur, temporal cutoff, skalabilitas
│   ├── 06_hyperparameter_tuning.py     # Class imbalance dan tuning parameter
│   ├── 07_prediction_analysis.py       # Confusion Matrix, error per modul, feature importance
│   ├── 08_export_visualization_data.py # Ekspor ringkasan metrik ke CSV lokal
│   └── 09_visualize_results.py         # Pembuatan grafik visualisasi
│
├── .gitignore
├── Dockerfile.spark
├── docker-compose.yml
├── README.md
└── requirements.txt
```

## Sumber Dataset dan Ketentuan Penilaian

### Sumber Dataset

Dataset yang digunakan adalah **Open University Learning Analytics Dataset (OULAD)** yang berasal dari The Open University, United Kingdom.

| Informasi | Keterangan |
| :--- | :--- |
| Sumber Resmi | [UCI Machine Learning Repository — Dataset ID 349](https://archive.ics.uci.edu/dataset/349/open+university+learning+analytics+dataset) |
| Sumber Alternatif | [Open University KMi](https://analyse.kmi.open.ac.uk/open_dataset) |
| Institusi Asal | The Open University, United Kingdom (UK) |
| Lisensi | Creative Commons Attribution 4.0 International (CC BY 4.0) |
| Jumlah Enrollment | 32.593 |
| Jumlah Mahasiswa Unik | 28.785 |
| Jumlah Modul | 7 modul (`AAA`–`GGG`) |
| Jumlah Presentasi | 22 presentasi (`B` = Februari, `J` = Oktober) |
| Log Aktivitas VLE | 10.655.280 baris |

### Komponen Dataset

Dataset OULAD terdiri dari tujuh file CSV utama yang disimpan pada direktori `data/raw/`.

| Nama File | Deskripsi | Jumlah Baris |
| :--- | :--- | :---: |
| `studentInfo.csv` | Data demografis mahasiswa dan status akhir (`final_result`). | 32.593 |
| `studentRegistration.csv` | Tanggal registrasi dan pengunduran diri (`date_unregistration`). | 32.593 |
| `assessments.csv` | Metadata penilaian (`TMA`, `CMA`, `Exam`), tenggat (`date`), dan bobot (`weight`). | 206 |
| `studentAssessment.csv` | Nilai asesmen mahasiswa (0–100) dan tanggal pengumpulan. | 173.912 |
| `courses.csv` | Daftar modul, presentasi, dan durasi perkuliahan (hari). | 22 |
| `vle.csv` | Daftar materi pembelajaran dan tipe aktivitas VLE. | 6.364 |
| `studentVle.csv` | Log klik harian mahasiswa (`sum_click`) pada setiap materi VLE. | 10.655.280 (~432,8 MB) |

### Aturan Penilaian dan Target Klasifikasi

Komponen penilaian pada dataset meliputi:

- **Tutor Marked Assessment (TMA)**
- **Computer Marked Assessment (CMA)**
- **Exam**

Ketentuan kelulusan tugas:

- Skor `>= 40` dinyatakan lulus (*Pass*).
- Skor `< 40` dinyatakan gagal (*Fail*).

Target klasifikasi dibagi menjadi dua skenario.

**1. Klasifikasi Multi-Kelas**

Menggunakan empat kategori hasil akhir mahasiswa:

| Kategori | Distribusi |
| :--- | :---: |
| `Pass` | 37,9% |
| `Withdrawn` | 31,2% |
| `Fail` | 21,6% |
| `Distinction` | 9,3% |

**2. Klasifikasi Biner**

Mengelompokkan hasil akhir mahasiswa menjadi dua kategori:

| Kategori | Label | Komposisi |
| :--- | :---: | :---: |
| Success | 0 | 47,2% |
| At-Risk | 1 | 52,8% |

Keterangan:

- **Success:** `Pass` + `Distinction`.
- **At-Risk:** `Fail` + `Withdrawn`.

## Metodologi dan Implementasi

Seluruh proses eksperimen dibagi menjadi beberapa tahapan, mulai dari eksplorasi data hingga evaluasi dan visualisasi hasil.

### 1. Data Exploration

Membaca tujuh file CSV dari HDFS, memeriksa skema, serta melakukan inspeksi kualitas data.

### 2. Data Understanding

Melakukan analisis eksploratif menggunakan Spark SQL, meliputi:

- Distribusi `final_result` berdasarkan modul.
- Rata-rata klik berdasarkan tipe aktivitas VLE (`quiz`, `oucontent`, dan `forumng`).
- Tingkat kelulusan berdasarkan `num_of_prev_attempts`.
- Analisis berdasarkan `imd_band`.

### 3. Preprocessing dan Feature Engineering

Menggabungkan tujuh tabel OULAD menjadi dataset tingkat *enrollment* dan menyimpannya dalam format **Parquet** ke `/oulad/processed/`.

Fitur yang dibangun meliputi:

- **Aktivitas VLE:** `total_clicks`, `active_days`, `clicks_quiz`, `clicks_oucontent`, dan `clicks_forumng`.
- **Metrik asesmen:** `avg_tma_score`, `avg_cma_score`, `weighted_score`, `assessment_pass_rate` (>= 40), `failed_assessment_count`, dan `late_submission_ratio`.
- **Atribut demografis:** karakteristik demografis mahasiswa.

Kolom `date_unregistration` dan `exam_score` dikecualikan untuk mencegah *data leakage*. Hal ini mempertimbangkan bahwa nilai ujian hanya tersedia pada dua modul dan tidak tersedia untuk mahasiswa `Withdrawn`.

Skrip juga mendukung parameter `--cutoff_day` untuk simulasi deteksi dini berdasarkan batas waktu pengamatan.

### 4. Model Training — Random Forest

Data dibagi menggunakan rasio **80:20** berdasarkan hash `id_student` dengan `seed=42`, sehingga tidak ada mahasiswa yang muncul pada data latih dan data uji sekaligus.

Tahapan preprocessing model:

1. `Imputer` untuk menangani nilai kosong menggunakan median.
2. `StringIndexer` dengan `handleInvalid="keep"` untuk mengonversi fitur kategorikal menjadi indeks numerik.
3. `VectorAssembler` untuk menggabungkan fitur menjadi vektor.
4. `RandomForestClassifier` untuk pelatihan model.

Konfigurasi model baseline:

| Parameter | Nilai |
| :--- | :--- |
| Jumlah Pohon (`numTrees`) | 100 |
| Kedalaman Maksimum (`maxDepth`) | 10 |
| Jumlah Bin Maksimum (`maxBins`) | 32 |
| Random Seed | 42 |

`StringIndexer` digunakan tanpa `OneHotEncoder` karena pohon keputusan dapat memisahkan nilai indeks kategorikal dan jumlah kategori setiap fitur (maksimum 13 untuk `region`) masih berada di bawah `maxBins`.

### 5. Experiment Scenarios

Menjalankan tiga jenis pengujian terstruktur.

**A. Ablation Study**

Membandingkan kontribusi kelompok fitur terhadap performa model.

| Skenario | Kelompok Fitur |
| :--- | :--- |
| S1 | Demografis saja |
| S2 | Demografis + Asesmen |
| S3 | Demografis + Asesmen + Log VLE |

**B. Temporal Cutoff**

Membandingkan performa model berdasarkan batas waktu pengamatan:

- Hari ke-60.
- Hari ke-120.
- Full Course.

**C. Scalability Testing**

Mengukur waktu pemrosesan dari pembacaan HDFS hingga pelatihan model berdasarkan ukuran data:

- 25% data.
- 50% data.
- 100% data.

### 6. Class Imbalance dan Hyperparameter Tuning

Membandingkan model tanpa pembobotan kelas dengan model yang menggunakan `weightCol` untuk meningkatkan kemampuan deteksi kelas minoritas, khususnya `Distinction` (9,3%).

Optimasi parameter dilakukan menggunakan `TrainValidationSplit` dengan parameter:

- `numTrees`
- `maxDepth`
- `impurity`

Pemilihan model terbaik didasarkan pada metrik **F1 Score**.

### 7. Prediction Analysis

Melakukan evaluasi model menggunakan beberapa metrik klasifikasi:

- Accuracy
- Precision
- Recall
- Weighted F1-Score
- F1-Score per kelas
- Confusion Matrix
- Error Analysis berdasarkan modul (`code_module`)
- Feature Importance

### 8. Export Visualization Data

Mengekspor ringkasan metrik dan hasil evaluasi dari HDFS ke CSV lokal untuk kebutuhan visualisasi.

### 9. Visualization

Menghasilkan grafik hasil eksperimen menggunakan Matplotlib dan Seaborn.

## Instalasi dan Cara Menjalankan

### Persyaratan Sistem

Sebelum menjalankan proyek, pastikan perangkat telah memiliki:

- Docker Desktop.
- Docker Compose.
- Python.
- PowerShell untuk menjalankan skrip otomatis.

### Menjalankan Seluruh Pipeline

Seluruh tahapan eksperimen dapat dijalankan sekaligus menggunakan perintah berikut melalui PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1
```

Perintah tersebut akan:

1. Menyalakan klaster Docker.
2. Mengunggah dataset CSV ke HDFS.
3. Menjalankan tahapan eksplorasi dan pemahaman data (`01`–`02`).
4. Menjalankan preprocessing dan feature engineering (`03`).
5. Melatih model Random Forest (`04`).
6. Menjalankan eksperimen fitur, temporal cutoff, dan skalabilitas (`05`).
7. Melakukan penanganan class imbalance dan hyperparameter tuning (`06`).
8. Menjalankan analisis prediksi dan ekspor data visualisasi (`07`–`08`).
9. Menghasilkan grafik visualisasi (`09`).

Log setiap pekerjaan tersimpan pada direktori `outputs/logs/`.

### Menjalankan Pipeline Secara Manual

Apabila ingin menjalankan setiap tahapan secara terpisah, gunakan perintah berikut.

#### Step 1 — Menjalankan Klaster dan Mengunggah Dataset ke HDFS

```bash
docker compose up -d --build

docker compose exec -T namenode hdfs dfs -mkdir -p /oulad/raw /oulad/processed /oulad/results /oulad/models

docker compose exec -T namenode hdfs dfs -put /data/raw/*.csv /oulad/raw/

docker compose exec -T namenode hdfs dfs -ls -h /oulad/raw

docker compose exec -T namenode hdfs fsck /oulad/raw/studentVle.csv -files -blocks
```

#### Step 2 — Eksplorasi dan Pemahaman Data (`01` dan `02`)

Membaca dataset dari HDFS, memeriksa skema, dan menjalankan analisis eksploratif menggunakan Spark SQL.

```bash
docker compose exec -T spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 --driver-memory 1g --executor-memory 1g /app/src/01_data_exploration.py

docker compose exec -T spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 --driver-memory 1g --executor-memory 1g /app/src/02_data_understanding.py
```

#### Step 3 — Preprocessing dan Feature Engineering (`03`)

Menggabungkan tujuh tabel OULAD, membangun fitur, dan menyimpan dataset dalam format Parquet.

**Full Course:**

```bash
docker compose exec -T spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 --driver-memory 1g --executor-memory 1g /app/src/03_prepare_dataset.py
```

**Temporal Cutoff Hari ke-60:**

```bash
docker compose exec -T spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 --driver-memory 1g --executor-memory 1g /app/src/03_prepare_dataset.py --cutoff_day 60
```

**Temporal Cutoff Hari ke-120:**

```bash
docker compose exec -T spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 --driver-memory 1g --executor-memory 1g /app/src/03_prepare_dataset.py --cutoff_day 120
```

#### Step 4 — Pelatihan Model Random Forest (`04`)

Pelatihan model dapat dijalankan menggunakan dua target klasifikasi.

**Klasifikasi Biner:**

```bash
docker compose exec -T spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 --driver-memory 1g --executor-memory 1g /app/src/04_train_random_forest.py --target binary
```

**Klasifikasi Multi-Kelas:**

```bash
docker compose exec -T spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 --driver-memory 1g --executor-memory 1g /app/src/04_train_random_forest.py --target multiclass
```

#### Step 5 — Eksperimen Fitur, Temporal Cutoff, dan Skalabilitas (`05`)

Menjalankan seluruh skenario eksperimen yang mencakup *ablation study*, temporal cutoff, dan pengujian skalabilitas.

```bash
docker compose exec -T spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 --driver-memory 1g --executor-memory 1g /app/src/05_experiment_scenarios.py
```

#### Step 6 — Class Imbalance dan Hyperparameter Tuning (`06`)

**Membandingkan Model Tanpa Bobot dan dengan `weightCol` pada Target Biner:**

```bash
docker compose exec -T spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 --driver-memory 1g --executor-memory 1g /app/src/06_hyperparameter_tuning.py --target binary --mode compare
```

**Grid Tuning dan Penyimpanan Model Terbaik pada Target Empat Kelas:**

```bash
docker compose exec -T spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 --driver-memory 1g --executor-memory 1g /app/src/06_hyperparameter_tuning.py --target multiclass --mode both
```

Proses grid tuning membutuhkan waktu sekitar 20 menit.

Jika grid tuning sudah pernah dijalankan dan hanya ingin melatih ulang model final menggunakan parameter yang diketahui, gunakan:

```bash
docker compose exec -T spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 --driver-memory 1g --executor-memory 1g /app/src/06_hyperparameter_tuning.py --target multiclass --mode final --num_trees 100 --max_depth 15 --impurity gini
```

#### Step 7 — Analisis Prediksi (`07`)

Mengevaluasi hasil prediksi menggunakan metrik klasifikasi, Confusion Matrix, analisis kesalahan per modul, dan Feature Importance.

```bash
docker compose exec -T spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 --driver-memory 1g --executor-memory 1g /app/src/07_prediction_analysis.py
```

#### Step 8 — Ekspor Data Visualisasi (`08`)

Mengekspor ringkasan hasil analisis dari HDFS ke CSV lokal.

```bash
docker compose exec -T spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 --driver-memory 1g --executor-memory 1g /app/src/08_export_visualization_data.py
```

#### Step 9 — Generate Visualization (`09`)

Menghasilkan grafik visualisasi berdasarkan data hasil eksperimen.

```bash
python src/09_visualize_results.py
```

### Konfigurasi Infrastruktur

Konfigurasi lingkungan pengujian menggunakan spesifikasi dan pengaturan berikut:

- `Dockerfile.spark` menambahkan NumPy dan Pandas ke image `apache/spark:3.5.6` karena PySpark MLlib membutuhkannya.
- Klaster dikonfigurasi untuk mesin dengan RAM 8 GB dan alokasi Docker sebesar 4 GB.
- Setiap job menggunakan `--driver-memory 1g` dan `--executor-memory 1g`.
- Konfigurasi `spark.sql.shuffle.partitions=8`.

## Bukti Eksekusi

Bukti implementasi dan pengujian infrastruktur tersedia pada direktori `outputs/screenshots/` dan `outputs/logs/`.

| Bukti | Berkas |
| :--- | :--- |
| NameNode UI (kapasitas dan kesehatan HDFS) | `outputs/screenshots/hdfs_namenode.png` |
| HDFS Explorer (isi `/oulad/raw`) | `outputs/screenshots/hdfs_browse_raw.png` |
| Spark Master UI (aplikasi selesai) | `outputs/screenshots/spark_master.png` |
| Spark Worker UI (2 core, 1.536 MB) | `outputs/screenshots/spark_worker.png` |
| Log perintah `ls`, `fsck`, `du`, dan daftar dataset/model | `outputs/logs/hdfs_evidence.txt` |

Ringkasan hasil pemeriksaan HDFS berdasarkan `hdfs_evidence.txt`:

- Tujuh file CSV tersimpan di `/oulad/raw`, termasuk `studentVle.csv` berukuran 432,8 MB.
- Pemeriksaan `fsck` melaporkan status **HEALTHY** dengan empat blok dan satu DataNode.
- Tiga dataset fitur Parquet berhasil dibuat:
  - `oulad_features_full`
  - `oulad_features_d60`
  - `oulad_features_d120`
- Tiga subsampel untuk pengujian skalabilitas berhasil dibuat.
- Tiga model berhasil disimpan di `/oulad/models`.

## Hasil Eksperimen

Seluruh hasil berikut diperoleh dari eksekusi pada klaster Docker (4 kontainer) dengan data uji sebanyak 6.526 *enrollment* (20%) yang tidak beririsan `id_student` dengan data latih sebanyak 26.067 *enrollment*.

### 1. Ringkasan Evaluasi Model

Hasil evaluasi model pada data uji:

| Target | Skenario Model | Accuracy | Weighted Precision | Weighted Recall | Weighted F1 | Macro F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Biner | S1 — Demografis Saja | 0,6273 | 0,6269 | 0,6273 | 0,6271 | 0,6247 |
| Biner | S2 — Demografis + Asesmen | 0,9231 | 0,9248 | 0,9231 | 0,9232 | 0,9229 |
| Biner | S3 — Lengkap (+ Log VLE) | **0,9389** | 0,9421 | 0,9389 | 0,9389 | 0,9388 |
| Biner | S3 — *Early Warning* (hari ke-60) | 0,8080 | 0,8185 | 0,8080 | 0,8079 | 0,8080 |
| Biner | S3 — *Early Warning* (hari ke-120) | 0,8639 | 0,8707 | 0,8639 | 0,8640 | 0,8639 |
| 4 Kelas | Baseline (tanpa bobot, depth 10) | **0,7394** | 0,7250 | 0,7394 | 0,7160 | 0,6621 |
| 4 Kelas | + `weightCol` (depth 10) | 0,7156 | 0,7298 | 0,7156 | 0,7175 | 0,6849 |
| 4 Kelas | Terbaik (*Weighted + Tuned*, depth 15) | 0,7366 | 0,7285 | 0,7366 | **0,7289** | **0,6913** |

**Interpretasi:**

- Fitur asesmen memberikan peningkatan terbesar, yaitu sekitar 29,6 poin accuracy.
- Penambahan log aktivitas VLE meningkatkan accuracy sebesar 1,6 poin.
- Pada hari ke-60, model biner mencapai accuracy 0,8080 untuk kebutuhan deteksi dini.
- Pembobotan kelas menurunkan accuracy klasifikasi empat kelas dari 0,7394 menjadi 0,7156, tetapi meningkatkan Macro F1 dari 0,6621 menjadi 0,6849.
- Hyperparameter tuning meningkatkan kembali accuracy menjadi 0,7366 sekaligus mempertahankan Macro F1 sebesar 0,6913.

### 2. Kinerja Per Kelas — Model Terbaik

Hasil evaluasi model terbaik untuk klasifikasi empat kelas (*Weighted + Tuned*):

| Kelas | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| Distinction | 0,5922 | 0,6782 | 0,6323 | 606 |
| Fail | 0,6047 | 0,4418 | 0,5106 | 1.444 |
| Pass | 0,8033 | 0,8503 | 0,8261 | 2.411 |
| Withdrawn | 0,7676 | 0,8271 | 0,7963 | 2.065 |

Kelas `Fail` tetap menjadi kategori dengan performa deteksi terendah.

Dari 1.444 mahasiswa dengan hasil aktual `Fail`:

- 516 mahasiswa diprediksi sebagai `Withdrawn`.
- 287 mahasiswa diprediksi sebagai `Pass`.

Kasus `Fail` dan `Withdrawn` memiliki sinyal yang serupa, terutama pada penurunan aktivitas pembelajaran dan tugas yang tidak diselesaikan, sehingga batas klasifikasi keduanya relatif tipis.

### 3. Kesalahan Prediksi per Modul

| Modul | Jumlah Data Uji | Accuracy (%) | Error (%) |
| :--- | :---: | :---: | :---: |
| AAA | 137 | 83,94 | 16,06 |
| BBB | 1.569 | 73,87 | 26,13 |
| CCC | 858 | 76,34 | 23,66 |
| DDD | 1.259 | 73,39 | 26,61 |
| EEE | 576 | 69,97 | 30,03 |
| FFF | 1.584 | 75,63 | 24,37 |
| GGG | 543 | 65,01 | 34,99 |

Modul `GGG` memiliki tingkat kesalahan prediksi tertinggi.

GGG juga merupakan satu-satunya modul yang bobot TMA/CMA-nya nol dan memiliki populasi yang lebih kecil (11,52% *Withdrawn*), sehingga pola kelasnya paling berbeda dari modul lainnya.

### 4. Fitur Paling Berpengaruh (Feature Importance)

Sepuluh fitur dengan kontribusi tertinggi terhadap model:

| Peringkat | Fitur | Importance |
| :---: | :--- | :---: |
| 1 | `recency_days` | 0,0920 |
| 2 | `weighted_score` | 0,0768 |
| 3 | `assessment_completion` | 0,0706 |
| 4 | `avg_assessment_score` | 0,0693 |
| 5 | `activity_span` | 0,0614 |
| 6 | `last_activity_day` | 0,0604 |
| 7 | `assessments_submitted` | 0,0400 |
| 8 | `avg_tma_score` | 0,0388 |
| 9 | `region` | 0,0274 |
| 10 | `active_days` | 0,0262 |

Sembilan dari sepuluh fitur teratas berasal dari kelompok asesmen dan VLE. Fitur demografis pertama yang muncul adalah `region` pada peringkat kesembilan, sedangkan `imd_band` berada pada peringkat kedua belas.

### 5. Uji Skalabilitas Waktu Pemrosesan

Pengujian skalabilitas dilakukan menggunakan tiga proporsi data.

| Proporsi Data | Jumlah Baris Log VLE | ETL & Agregasi (detik) | Training RF (detik) | Total Waktu (detik) | Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 25% | 2.693.460 | 27,58 | 29,23 | 56,81 | 0,9398 |
| 50% | 5.362.769 | 30,78 | 31,32 | 62,10 | 0,9412 |
| 100% | 10.655.280 | 37,34 | 69,33 | 106,67 | 0,9379 |

**Analisis:**

- Waktu ETL hanya meningkat sekitar 35% ketika volume log bertambah empat kali lipat.
- Waktu pelatihan meningkat sekitar 2,4 kali.
- Accuracy relatif stabil pada ketiga ukuran data, yaitu 0,9379–0,9412.

Hasil tersebut menunjukkan bahwa proses ETL mampu menangani peningkatan volume data dengan pertumbuhan waktu pemrosesan yang relatif terkendali pada konfigurasi pengujian.

## Visualisasi

Seluruh grafik hasil eksperimen disimpan pada direktori `outputs/visualizations/`.

| Berkas | Deskripsi |
| :--- | :--- |
| `01_class_distribution.png` | Distribusi empat kategori hasil akhir mahasiswa. |
| `02_result_by_module.png` | Komposisi hasil akhir berdasarkan modul. |
| `03_vle_activity.png` | Total klik berdasarkan tipe aktivitas VLE (skala log). |
| `04_ablation_metrics.png` | Perbandingan performa S1, S2, dan S3. |
| `05_temporal_cutoff.png` | Pengaruh temporal cutoff hari ke-60, ke-120, dan Full Course. |
| `06_scalability.png` | Waktu ETL dan pelatihan berdasarkan ukuran data. |
| `07_confusion_matrix.png` | Confusion Matrix model terbaik. |
| `08_feature_importance.png` | Lima belas fitur dengan importance tertinggi. |
| `09_module_error.png` | Tingkat kesalahan prediksi per modul. |
| `10_class_metrics.png` | Precision, Recall, dan F1-Score per kelas. |
| `11_imbalance_comparison.png` | Efek penggunaan `weightCol`. |
| `12_registration.png` | Success rate berdasarkan waktu registrasi. |

## Referensi

1. Kuzilek, J., Hlosta, M., & Zdrahal, Z. (2017). *Open University Learning Analytics dataset.* Scientific Data, 4(1), 170171. [https://doi.org/10.1038/sdata.2017.171](https://doi.org/10.1038/sdata.2017.171)

2. Balabied, S. A. A., & Eid, H. F. (2023). *Utilizing random forest algorithm for early detection of academic underperformance in open learning environments.* PeerJ Computer Science (PMC10703007).

3. Laksono, T. A., & Andriyani, W. (2025). *Perbandingan Apache Airflow dan Apache Spark dalam Proses ETL untuk Memprediksi DropOut dan Keberhasilan Akademik Mahasiswa.* Jurnal Informatika dan Rekayasa Perangkat Lunak, 7(2), 244–250.

4. Frontiers in Education. (2026). *Early warning of academic risk from the first four weeks of online learning activity and assessment performance: a leakage-controlled, demographic-data-minimizing study on the OULAD benchmark.* [https://doi.org/10.3389/feduc.2026.1917092](https://doi.org/10.3389/feduc.2026.1917092)

5. MDPI Data. (2026). *Explainable Early Warnings for Dropout in Distance Education Through Longitudinal Assessment Trajectories: Evidence from the Open University Learning Analytics Dataset.* [https://www.mdpi.com/2306-5729/11/11/281](https://www.mdpi.com/2306-5729/11/11/281)

6. Apache Spark Documentation. *MLlib PySpark API: RandomForestClassifier.* [https://spark.apache.org/docs/latest/api/python/reference/api/pyspark.ml.classification.RandomForestClassifier.html](https://spark.apache.org/docs/latest/api/python/reference/api/pyspark.ml.classification.RandomForestClassifier.html)

7. Apache Hadoop Documentation. *HDFS Architecture Guide.*

---

**Big Data Analytics & Machine Learning Project**
