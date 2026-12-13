# Analisis dan Prediksi Performa Akademik Mahasiswa pada Open University Learning Analytics Dataset (OULAD) Menggunakan Random Forest dan Apache Spark MLlib

## Deskripsi Proyek

Proyek ini merupakan implementasi **Big Data Analytics** dan **Machine Learning** terdistribusi untuk menganalisis pola interaksi belajar serta memprediksi performa akademik mahasiswa pada **Open University Learning Analytics Dataset (OULAD)**. Seluruh alur kerja mulai dari penyimpanan data mentah, pembersihan dan penggabungan multi-tabel, agregasi jutaan baris log aktivitas *Virtual Learning Environment* (VLE), hingga pelatihan dan evaluasi model **Random Forest** dijalankan di atas klaster **Hadoop HDFS** dan **Apache Spark (Spark SQL & Spark MLlib)** yang dikemas menggunakan **Docker Compose**.

---

## Tujuan Penelitian

1. Melakukan eksplorasi dan analisis karakteristik data akademik, demografis, serta log interaksi belajar mahasiswa pada OULAD secara terdistribusi.
2. Mengidentifikasi distribusi kategori hasil akhir (*Distinction*, *Pass*, *Fail*, *Withdrawn*) serta pola aktivitas VLE dan ketepatan pengumpulan asesmen yang memengaruhi kelulusan.
3. Membangun pipeline klasifikasi terdistribusi menggunakan algoritma **Random Forest** pada **Apache Spark MLlib** yang mengikuti ketentuan penilaian resmi The Open University (UK).
4. Mengevaluasi kontribusi kelompok fitur (*ablation study*) serta menguji skenario batas waktu (*temporal cutoff*) untuk mencegah *data leakage* pada deteksi dini mahasiswa berisiko.
5. Menangani ketidakseimbangan kelas menggunakan pembobotan kelas (`weightCol`) serta mengoptimalkan parameter model melalui *hyperparameter tuning* (`TrainValidationSplit`).
6. Mengukur skalabilitas waktu pemrosesan klaster Spark pada berbagai ukuran data serta menyajikan hasil analisis dan evaluasi melalui visualisasi.

---

## Teknologi yang Digunakan

* **Bahasa Pemrograman:** Python
* **Distributed Storage:** Hadoop HDFS (`hdfs://namenode:9000`)
* **Distributed Processing & ML:** Apache Spark, Spark SQL / DataFrame API, Spark MLlib (`RandomForestClassifier`)
* **Containerization:** Docker & Docker Compose
* **Pengolahan & Visualisasi Lokal:** NumPy, Pandas, Matplotlib, Seaborn

---

## Layanan Docker Compose & Port Monitoring

| Layanan | Peran | Port Web UI |
| :--- | :--- | :--- |
| `namenode` | Hadoop HDFS NameNode (manajemen metadata & direktori) | `http://localhost:9870` |
| `datanode` | Hadoop HDFS DataNode (penyimpanan blok data) | `http://localhost:9864` |
| `spark-master` | Spark Master (koordinator klaster & penjadwalan *job*) | `http://localhost:8080` |
| `spark-worker` | Spark Worker (eksekutor pemrosesan terdistribusi) | `http://localhost:8081` |

---

## Struktur Repositori

```text
OULAD-Academic-Performance/
├── config/
│   └── hadoop/
│       ├── core-site.xml
│       └── hdfs-site.xml
├── data/
│   └── raw/                            # 7 file CSV mentah OULAD
├── docs/
│   ├── artikel.md                      # Draf artikel ilmiah (Bahasa Indonesia)
│   ├── presentasi.md                   # Kerangka slide & skenario demo
│   └── kontribusi.md                   # Tabel kontribusi anggota
├── outputs/
│   ├── analysis/                       # Ringkasan hasil evaluasi (CSV)
│   ├── logs/                           # Log eksekusi setiap spark-submit
│   ├── screenshots/                    # Bukti HDFS & Spark UI
│   └── visualizations/                 # Grafik hasil analisis (PNG 300 DPI)
├── scripts/
│   └── run_all.ps1                     # Orkestrasi seluruh pipeline dari nol
├── src/
│   ├── oulad_common.py                 # Skema, pembaca HDFS, feature engineering, evaluasi
│   ├── smoke_test_pipeline.py          # Uji cepat pipeline MLlib sebelum eksekusi penuh
│   ├── 01_data_exploration.py          # Pembacaan data dari HDFS & inspeksi skema
│   ├── 02_data_understanding.py        # Analisis eksploratif (EDA) dengan Spark SQL
│   ├── 03_prepare_dataset.py           # Join multi-tabel, rekayasa fitur, & ekspor Parquet
│   ├── 04_train_random_forest.py       # Pipeline dasar Random Forest Spark MLlib
│   ├── 05_experiment_scenarios.py      # Eksperimen fitur, temporal cutoff, & skalabilitas data
│   ├── 06_hyperparameter_tuning.py     # Penanganan class imbalance & tuning parameter
│   ├── 07_prediction_analysis.py       # Analisis Confusion Matrix, error per modul, & fitur penting
│   ├── 08_export_visualization_data.py # Ekspor ringkasan metrik dari HDFS ke CSV lokal
│   └── 09_visualize_results.py         # Pembuatan grafik visualisasi lokal
├── .gitignore
├── Dockerfile.spark                    # Image Spark + NumPy/Pandas untuk PySpark MLlib
├── docker-compose.yml
├── readme.md
└── requirements.txt
```

---

## Sumber Dataset & Ketentuan Penilaian

* **Sumber Resmi:** [UCI Machine Learning Repository — Dataset ID 349](https://archive.ics.uci.edu/dataset/349/open+university+learning+analytics+dataset) / [Open University KMi](https://analyse.kmi.open.ac.uk/open_dataset)
* **Institusi Asal:** The Open University, United Kingdom (UK)
* **Lisensi:** Creative Commons Attribution 4.0 International (CC BY 4.0)
* **Skala Data:** 32.593 *enrollments* (28.785 mahasiswa unik) pada 7 modul (`AAA`–`GGG`), 22 *presentations* (`B` = Februari, `J` = Oktober), dan **10.655.280 baris** log interaksi VLE.

### Tabel Dataset (`data/raw/`)

| Nama File | Deskripsi | Jumlah Baris |
| :--- | :--- | :--- |
| `studentInfo.csv` | Data demografis mahasiswa dan status akhir (`final_result`) | 32.593 |
| `studentRegistration.csv` | Tanggal registrasi dan pengunduran diri (`date_unregistration`) | 32.593 |
| `assessments.csv` | Metadata penilaian (`TMA`, `CMA`, `Exam`), tenggat (`date`), bobot (`weight`) | 206 |
| `studentAssessment.csv` | Nilai asesmen mahasiswa (0–100) dan tanggal pengumpulan | 173.912 |
| `courses.csv` | Daftar modul, presentasi, dan durasi perkuliahan (hari) | 22 |
| `vle.csv` | Daftar materi pembelajaran dan tipe aktivitas di VLE | 6.364 |
| `studentVle.csv` | Log klik harian mahasiswa (`sum_click`) pada setiap materi VLE | 10.655.280 (~432,8 MB) |

### Aturan Penilaian Kampus & Target Klasifikasi

* **Komponen Penilaian:** *Tutor Marked Assessment* (**TMA**), *Computer Marked Assessment* (**CMA**), dan **Exam** (TMA + CMA berbobot total 100%; Exam dihitung terpisah berbobot 100%).
* **Ambang Kelulusan Tugas:** Skor **>= 40** dinyatakan lulus (*Pass*), skor **< 40** dinyatakan gagal (*Fail*).
* **Skema Target Klasifikasi:**
  * **Multi-Kelas (4 Kelas Resmi Kampus):** `Pass` (37,9%), `Withdrawn` (31,2%), `Fail` (21,6%), dan `Distinction` (9,3%).
  * **Biner (*Success* vs *At-Risk*):** `0` (*Success*: `Pass` + `Distinction` = 47,2%) dan `1` (*At-Risk*: `Fail` + `Withdrawn` = 52,8%).

---

## Alur Eksperimen & Cara Menjalankan

Seluruh langkah di bawah dapat dijalankan sekaligus dengan:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1
```

Perintah tersebut menyalakan klaster, mengunggah CSV, menjalankan `01`–`08`, lalu membuat grafik `09`. Log setiap job tersimpan di `outputs/logs/`.

### Step 1 — Menjalankan Klaster & Mengunggah Dataset ke HDFS

```bash
docker compose up -d --build
docker compose exec -T namenode hdfs dfs -mkdir -p /oulad/raw /oulad/processed /oulad/results /oulad/models
docker compose exec -T namenode hdfs dfs -put /data/raw/*.csv /oulad/raw/
docker compose exec -T namenode hdfs dfs -ls -h /oulad/raw
docker compose exec -T namenode hdfs fsck /oulad/raw/studentVle.csv -files -blocks
```

> Catatan: `Dockerfile.spark` menambahkan NumPy dan Pandas ke image `apache/spark:3.5.6` karena PySpark MLlib membutuhkannya. Klaster dikonfigurasi untuk mesin 8 GB (Docker 4 GB), sehingga setiap job memakai `--driver-memory 1g` dan `--executor-memory 1g` dengan `spark.sql.shuffle.partitions=8`.

### Step 2 — Eksplorasi & Pemahaman Data (`01` & `02`)
Membaca 7 file CSV dari HDFS, memeriksa skema/kualitas data, serta menjalankan analisis Spark SQL (distribusi `final_result` per modul, rata-rata klik per tipe aktivitas VLE `quiz`/`oucontent`/`forumng`, dan tingkat kelulusan berdasarkan `num_of_prev_attempts` serta `imd_band`).

```bash
docker compose exec -T spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 --driver-memory 1g --executor-memory 1g /app/src/01_data_exploration.py
docker compose exec -T spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 --driver-memory 1g --executor-memory 1g /app/src/02_data_understanding.py
```

### Step 3 — Preprocessing & Rekayasa Fitur (`03`)
Menggabungkan 7 tabel OULAD menjadi dataset tingkat *enrollment* dan menyimpannya dalam format **Parquet** ke `/oulad/processed/`. Fitur yang dibangun meliputi agregasi klik VLE (`total_clicks`, `active_days`, `clicks_quiz`, `clicks_oucontent`, `clicks_forumng`), metrik penilaian (`avg_tma_score`, `avg_cma_score`, `weighted_score`, `assessment_pass_rate` >= 40, `failed_assessment_count`, `late_submission_ratio`), serta atribut demografis. Kolom `date_unregistration` dan `exam_score` dikecualikan untuk mencegah *data leakage* (nilai ujian hanya tersedia pada 2 modul dan tidak ada pada mahasiswa *Withdrawn*). Skrip mendukung parameter `--cutoff_day` untuk simulasi deteksi dini.

```bash
docker compose exec -T spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 --driver-memory 1g --executor-memory 1g /app/src/03_prepare_dataset.py
docker compose exec -T spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 --driver-memory 1g --executor-memory 1g /app/src/03_prepare_dataset.py --cutoff_day 60
docker compose exec -T spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 --driver-memory 1g --executor-memory 1g /app/src/03_prepare_dataset.py --cutoff_day 120
```

### Step 4 — Pelatihan Model Baseline Random Forest (`04`)
Membagi data **80:20** berdasarkan hash `id_student` (`seed=42`) sehingga tidak ada mahasiswa yang muncul di data latih dan data uji sekaligus, lalu menerapkan `Imputer` (median), `StringIndexer` (`handleInvalid="keep"`), dan `VectorAssembler` sebelum melatih `RandomForestClassifier` (100 pohon, `maxDepth=10`, `maxBins=32`). `StringIndexer` memetakan kategori ke indeks numerik; indeks ini dipakai langsung tanpa `OneHotEncoder` karena pohon keputusan dapat memisahkannya dan jumlah kategori setiap fitur (maksimum 13 untuk `region`) masih di bawah `maxBins`.

```bash
docker compose exec -T spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 --driver-memory 1g --executor-memory 1g /app/src/04_train_random_forest.py --target binary
docker compose exec -T spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 --driver-memory 1g --executor-memory 1g /app/src/04_train_random_forest.py --target multiclass
```

### Step 5 — Skenario Eksperimen Fitur, Temporal Cutoff & Skalabilitas (`05`)
Menjalankan tiga pengujian terstruktur:
1. **Ablation Study Fitur:** Membandingkan model **Demografis Saja (S1)** vs **Demografis + Asesmen (S2)** vs **Lengkap + 10,65 Juta Log VLE (S3)**.
2. **Temporal Cutoff:** Membandingkan performa model S3 pada batas waktu **Hari ke 60** (tanpa `exam_score`), **Hari ke 120**, dan **Full Course**.
3. **Uji Skalabilitas:** Mengukur waktu pemrosesan (detik) dari pembacaan HDFS hingga pelatihan model pada **25%**, **50%**, dan **100%** data.

```bash
docker compose exec -T spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 --driver-memory 1g --executor-memory 1g /app/src/05_experiment_scenarios.py
```

### Step 6 — Penanganan Class Imbalance & Hyperparameter Tuning (`06`)
Membandingkan model tanpa bobot vs dengan **`weightCol`** (untuk mengangkat deteksi kelas minoritas `Distinction` 9,3%), lalu mencari kombinasi parameter terbaik (`numTrees`, `maxDepth`, `impurity`) menggunakan **`TrainValidationSplit`** (rasio 80:20 pada data latih) berdasarkan metrik **F1 Score**.

```bash
# Bandingkan tanpa bobot vs weightCol pada target biner
docker compose exec -T spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 --driver-memory 1g --executor-memory 1g /app/src/06_hyperparameter_tuning.py --target binary --mode compare
# Grid tuning + simpan model terbaik pada target 4 kelas (sekitar 20 menit)
docker compose exec -T spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 --driver-memory 1g --executor-memory 1g /app/src/06_hyperparameter_tuning.py --target multiclass --mode both
```

Jika grid tuning sudah pernah dijalankan dan hanya ingin melatih ulang model final dengan parameter yang diketahui, gunakan `--mode final --num_trees 100 --max_depth 15 --impurity gini`.

### Step 7–9 — Analisis Prediksi, Ekspor & Visualisasi (`07`–`09`)
Mengevaluasi **Accuracy, Precision, Recall, F1-Score (Weighted & per kelas), Confusion Matrix**, analisis kesalahan per modul (`code_module`), dan **Feature Importance**, lalu mengekspor ringkasan ke CSV lokal untuk divisualisasikan.

```bash
docker compose exec -T spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 --driver-memory 1g --executor-memory 1g /app/src/07_prediction_analysis.py
docker compose exec -T spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 --driver-memory 1g --executor-memory 1g /app/src/08_export_visualization_data.py
python src/09_visualize_results.py
```

---

## Bukti Eksekusi (HDFS & Spark)

| Bukti | Berkas |
| :--- | :--- |
| NameNode UI (kapasitas & kesehatan HDFS) | `outputs/screenshots/hdfs_namenode.png` |
| HDFS Explorer — isi `/oulad/raw` | `outputs/screenshots/hdfs_browse_raw.png` |
| Spark Master UI (aplikasi selesai) | `outputs/screenshots/spark_master.png` |
| Spark Worker UI (2 core, 1.536 MB) | `outputs/screenshots/spark_worker.png` |
| Log perintah `ls`, `fsck`, `du`, dan daftar dataset/model | `outputs/logs/hdfs_evidence.txt` |

Ringkasan dari `hdfs_evidence.txt`: 7 CSV tersimpan di `/oulad/raw` (termasuk `studentVle.csv` 432,8 MB), `fsck` melaporkan **HEALTHY** dengan 4 blok dan 1 data node, tiga dataset fitur Parquet (`oulad_features_full`, `oulad_features_d60`, `oulad_features_d120`), tiga subsampel skalabilitas, dan tiga model tersimpan di `/oulad/models`.

---

## Hasil Eksperimen

Seluruh angka di bawah dihasilkan dari eksekusi nyata pada klaster Docker (4 kontainer) dengan data uji 6.526 *enrollment* (20%) yang tidak beririsan `id_student` dengan data latih 26.067 *enrollment*.

### 1. Ringkasan Evaluasi Model (Data Uji)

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

**Interpretasi singkat**

- Fitur asesmen adalah lompatan terbesar (+29,6 poin accuracy); log VLE menambah 1,6 poin.
- Pada hari ke-60 model biner sudah mencapai 0,8080, cukup untuk menyaring mahasiswa yang perlu dihubungi sebelum asesmen akhir.
- Pembobotan kelas menurunkan accuracy 4-kelas (0,7394 → 0,7156) tetapi menaikkan macro F1 (0,6621 → 0,6849) karena kelas minoritas lebih terdeteksi.
- Penyetelan hiperparameter memulihkan sebagian accuracy (0,7156 → 0,7366) sekaligus mempertahankan macro F1 tinggi (0,6913).

### 2. Kinerja per Kelas — Model Terbaik (4 Kelas, *Weighted + Tuned*)

| Kelas | Precision | Recall | F1 | Support |
| :--- | :---: | :---: | :---: | :---: |
| Distinction | 0,5922 | 0,6782 | 0,6323 | 606 |
| Fail | 0,6047 | 0,4418 | 0,5106 | 1.444 |
| Pass | 0,8033 | 0,8503 | 0,8261 | 2.411 |
| Withdrawn | 0,7676 | 0,8271 | 0,7963 | 2.065 |

Kelas `Fail` tetap paling sulit: 516 dari 1.444 mahasiswa *Fail* diprediksi *Withdrawn* dan 287 diprediksi *Pass*. Kasus *Fail* dan *Withdrawn* memang berbagi sinyal serupa (aktivitas menurun, tugas tidak selesai), sehingga batas keduanya tipis.

### 3. Kesalahan Prediksi per Modul

| Modul | N uji | Accuracy (%) | Error (%) |
| :--- | :---: | :---: | :---: |
| AAA | 137 | 83,94 | 16,06 |
| BBB | 1.569 | 73,87 | 26,13 |
| CCC | 858 | 76,34 | 23,66 |
| DDD | 1.259 | 73,39 | 26,61 |
| EEE | 576 | 69,97 | 30,03 |
| FFF | 1.584 | 75,63 | 24,37 |
| GGG | 543 | 65,01 | 34,99 |

Modul GGG memiliki error tertinggi. GGG juga satu-satunya modul yang bobot TMA/CMA-nya nol dan populasinya kecil (11,52% *Withdrawn*), sehingga pola kelasnya paling berbeda dari modul lain.

### 4. Fitur Paling Berpengaruh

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

Sembilan dari sepuluh fitur teratas berasal dari kelompok asesmen dan VLE. Fitur demografis baru muncul pada peringkat kesembilan (`region`) dan kedua belas (`imd_band`).

### 5. Uji Skalabilitas Waktu Pemrosesan

| Proporsi Data | Jumlah Baris Log VLE | Waktu ETL & Agregasi (detik) | Waktu Pelatihan RF (detik) | Total Waktu (detik) | Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 25% | 2.693.460 | 27,58 | 29,23 | 56,81 | 0,9398 |
| 50% | 5.362.769 | 30,78 | 31,32 | 62,10 | 0,9412 |
| 100% | 10.655.280 | 37,34 | 69,33 | 106,67 | 0,9379 |

Waktu ETL hanya naik 35% saat volume log naik empat kali lipat, sedangkan waktu pelatihan naik sekitar 2,4 kali. Accuracy stabil pada ketiga ukuran data (0,9379–0,9412), menandakan subsampel tingkat mahasiswa tetap representatif.

### 6. Visualisasi

| Berkas | Isi |
| :--- | :--- |
| `outputs/visualizations/01_class_distribution.png` | Distribusi empat kategori hasil akhir |
| `outputs/visualizations/02_result_by_module.png` | Komposisi hasil akhir per modul |
| `outputs/visualizations/03_vle_activity.png` | Total klik per tipe aktivitas VLE (skala log) |
| `outputs/visualizations/04_ablation_metrics.png` | Perbandingan S1/S2/S3 |
| `outputs/visualizations/05_temporal_cutoff.png` | Pengaruh cutoff hari 60/120/penuh |
| `outputs/visualizations/06_scalability.png` | Waktu ETL dan pelatihan vs ukuran data |
| `outputs/visualizations/07_confusion_matrix.png` | Confusion matrix model terbaik |
| `outputs/visualizations/08_feature_importance.png` | 15 fitur teratas |
| `outputs/visualizations/09_module_error.png` | Error per modul |
| `outputs/visualizations/10_class_metrics.png` | Precision/recall/F1 per kelas |
| `outputs/visualizations/11_imbalance_comparison.png` | Efek `weightCol` |
| `outputs/visualizations/12_registration.png` | Success rate berdasarkan waktu registrasi |

---

## Referensi

1. Kuzilek, J., Hlosta, M., & Zdrahal, Z. (2017). *Open University Learning Analytics dataset.* Scientific Data, 4(1), 170171. https://doi.org/10.1038/sdata.2017.171
2. Balabied, S. A. A., & Eid, H. F. (2023). *Utilizing random forest algorithm for early detection of academic underperformance in open learning environments.* PeerJ Computer Science (PMC10703007).
3. Laksono, T. A., & Andriyani, W. (2025). *Perbandingan Apache Airflow dan Apache Spark dalam Proses ETL untuk Memprediksi DropOut dan Keberhasilan Akademik Mahasiswa.* Jurnal Informatika dan Rekayasa Perangkat Lunak, 7(2), 244–250.
4. Frontiers in Education. (2026). *Early warning of academic risk from the first four weeks of online learning activity and assessment performance: a leakage-controlled, demographic-data-minimizing study on the OULAD benchmark.* https://doi.org/10.3389/feduc.2026.1917092
5. MDPI Data. (2026). *Explainable Early Warnings for Dropout in Distance Education Through Longitudinal Assessment Trajectories: Evidence from the Open University Learning Analytics Dataset.* https://www.mdpi.com/2306-5729/11/11/281
6. Apache Spark Documentation. *MLlib PySpark API: RandomForestClassifier.* https://spark.apache.org/docs/latest/api/python/reference/api/pyspark.ml.classification.RandomForestClassifier.html
7. Apache Hadoop Documentation. *HDFS Architecture Guide.*
