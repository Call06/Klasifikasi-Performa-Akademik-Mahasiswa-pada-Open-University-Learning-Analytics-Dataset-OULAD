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
├── outputs/
│   ├── analysis/                       # Ringkasan hasil evaluasi (CSV)
│   └── visualizations/                 # Grafik hasil analisis (PNG 300 DPI)
├── src/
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
├── docker-compose.yml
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

### Step 1 — Menjalankan Klaster & Mengunggah Dataset ke HDFS

```bash
docker-compose up -d
docker exec -it namenode hdfs dfs -mkdir -p /oulad/raw /oulad/processed /oulad/results
docker exec -it namenode hdfs dfs -put /data/raw/*.csv /oulad/raw/
docker exec -it namenode hdfs dfs -ls -h /oulad/raw
docker exec -it namenode hdfs fsck /oulad/raw/studentVle.csv -files -blocks
```

### Step 2 — Eksplorasi & Pemahaman Data (`01` & `02`)
Membaca 7 file CSV dari HDFS, memeriksa skema/kualitas data, serta menjalankan analisis Spark SQL (distribusi `final_result` per modul, rata-rata klik per tipe aktivitas VLE `quiz`/`oucontent`/`forumng`, dan tingkat kelulusan berdasarkan `num_of_prev_attempts` serta `imd_band`).

```bash
docker exec -it spark-master spark-submit --master spark://spark-master:7077 --driver-memory 2g --executor-memory 2g /app/src/01_data_exploration.py
docker exec -it spark-master spark-submit --master spark://spark-master:7077 --driver-memory 2g --executor-memory 2g /app/src/02_data_understanding.py
```

### Step 3 — Preprocessing & Rekayasa Fitur (`03`)
Menggabungkan 7 tabel OULAD menjadi dataset tingkat *enrollment* dan menyimpannya dalam format **Parquet** ke `/oulad/processed/`. Fitur yang dibangun meliputi agregasi klik VLE (`total_clicks`, `active_days`, `clicks_quiz`, `clicks_oucontent`, `clicks_forumng`), metrik penilaian (`avg_tma_score`, `avg_cma_score`, `weighted_score`, `assessment_pass_rate` >= 40, `failed_assessment_count`, `late_submission_ratio`), serta atribut demografis. Kolom `date_unregistration` dikecualikan untuk mencegah *data leakage*, dan skrip mendukung parameter `--cutoff_day` untuk simulasi deteksi dini.

```bash
docker exec -it spark-master spark-submit --master spark://spark-master:7077 --driver-memory 2g --executor-memory 2g /app/src/03_prepare_dataset.py
```

### Step 4 — Pelatihan Model Baseline Random Forest (`04`)
Membagi data **80:20** (`seed=42`), menerapkan `Imputer` (median), `StringIndexer` (`handleInvalid="keep"`, tanpa `OneHotEncoder` karena `RandomForestClassifier` Spark MLlib mendukung fitur kategorikal secara *native* hingga `maxBins=32`), dan `VectorAssembler` untuk melatih model baseline.

```bash
docker exec -it spark-master spark-submit --master spark://spark-master:7077 --driver-memory 2g --executor-memory 2g /app/src/04_train_random_forest.py
```

### Step 5 — Skenario Eksperimen Fitur, Temporal Cutoff & Skalabilitas (`05`)
Menjalankan tiga pengujian terstruktur:
1. **Ablation Study Fitur:** Membandingkan model **Demografis Saja (S1)** vs **Demografis + Asesmen (S2)** vs **Lengkap + 10,65 Juta Log VLE (S3)**.
2. **Temporal Cutoff:** Membandingkan performa model S3 pada batas waktu **Hari ke 60** (tanpa `exam_score`), **Hari ke 120**, dan **Full Course**.
3. **Uji Skalabilitas:** Mengukur waktu pemrosesan (detik) dari pembacaan HDFS hingga pelatihan model pada **25%**, **50%**, dan **100%** data.

```bash
docker exec -it spark-master spark-submit --master spark://spark-master:7077 --driver-memory 2g --executor-memory 2g /app/src/05_experiment_scenarios.py
```

### Step 6 — Penanganan Class Imbalance & Hyperparameter Tuning (`06`)
Membandingkan model tanpa bobot vs dengan **`weightCol`** (untuk mengangkat deteksi kelas minoritas `Distinction` 9,3%), lalu mencari kombinasi parameter terbaik (`numTrees`, `maxDepth`, `impurity`) menggunakan **`TrainValidationSplit`** (rasio 80:20 pada data latih) berdasarkan metrik **F1 Score**.

```bash
docker exec -it spark-master spark-submit --master spark://spark-master:7077 --driver-memory 2g --executor-memory 2g /app/src/06_hyperparameter_tuning.py
```

### Step 7–9 — Analisis Prediksi, Ekspor & Visualisasi (`07`–`09`)
Mengevaluasi **Accuracy, Precision, Recall, F1-Score (Weighted & per kelas), Confusion Matrix**, analisis kesalahan per modul (`code_module`), dan **Feature Importance**, lalu mengekspor ringkasan ke CSV lokal untuk divisualisasikan.

```bash
docker exec -it spark-master spark-submit --master spark://spark-master:7077 --driver-memory 2g --executor-memory 2g /app/src/07_prediction_analysis.py
docker exec -it spark-master spark-submit --master spark://spark-master:7077 --driver-memory 2g --executor-memory 2g /app/src/08_export_visualization_data.py
python src/09_visualize_results.py
```

---

## Hasil Eksperimen

> Bagian ini diisi setelah seluruh skrip (`01`–`09`) selesai dijalankan pada klaster Docker.

### 1. Ringkasan Evaluasi Model (Data Uji)

| Skenario Model | Accuracy | Weighted Precision | Weighted Recall | Weighted F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| S1 — Demografis Saja | - | - | - | - |
| S2 — Demografis + Asesmen | - | - | - | - |
| S3 — Lengkap (+ Log VLE) | - | - | - | - |
| S3 — *Early Warning* (Hari ke-60) | - | - | - | - |
| Model Terbaik (*Weighted + Tuned*) | - | - | - | - |

### 2. Uji Skalabilitas Waktu Pemrosesan

| Proporsi Data | Jumlah Baris Log VLE | Waktu ETL & Agregasi (detik) | Waktu Pelatihan RF (detik) | Total Waktu (detik) |
| :--- | :---: | :---: | :---: | :---: |
| 25% | ~2,66 juta | - | - | - |
| 50% | ~5,32 juta | - | - | - |
| 100% | 10,65 juta | - | - | - |

---

## Referensi

1. Kuzilek, J., Hlosta, M., & Zdrahal, Z. (2017). *Open University Learning Analytics dataset.* Scientific Data, 4(1), 170171. https://doi.org/10.1038/sdata.2017.171
2. Balabied, S. A. A., & Eid, H. F. (2023). *Utilizing random forest algorithm for early detection of academic underperformance in open learning environments.* PeerJ Computer Science (PMC10703007).
3. Laksono, T. A., & Andriyani, W. (2025). *Perbandingan Apache Airflow dan Apache Spark dalam Proses ETL untuk Memprediksi DropOut dan Keberhasilan Akademik Mahasiswa.* Jurnal Informatika dan Rekayasa Perangkat Lunak, 7(2), 244–250.
4. Frontiers in Education. (2026). *Early warning of academic risk from the first four weeks of online learning activity and assessment performance: a leakage-controlled, demographic-data-minimizing study on the OULAD benchmark.* https://doi.org/10.3389/feduc.2026.1917092
5. MDPI Data. (2026). *Explainable Early Warnings for Dropout in Distance Education Through Longitudinal Assessment Trajectories: Evidence from the Open University Learning Analytics Dataset.* https://www.mdpi.com/2306-5729/11/11/281
6. Apache Spark Documentation. *MLlib PySpark API: RandomForestClassifier.* https://spark.apache.org/docs/latest/api/python/reference/api/pyspark.ml.classification.RandomForestClassifier.html
7. Apache Hadoop Documentation. *HDFS Architecture Guide.*
