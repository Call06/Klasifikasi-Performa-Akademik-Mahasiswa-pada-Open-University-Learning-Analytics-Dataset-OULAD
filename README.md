 # Klasifikasi Performa Akademik Mahasiswa pada Open University Learning Analytics Dataset (OULAD) Menggunakan Apache Spark MLlib dan Algoritma Random Forest

Proyek akhir mata kuliah **Big Data** (Program Studi S1 Informatika, Fakultas Teknik, Universitas Negeri Surabaya) yang mengimplementasikan alur pemrosesan data terdistribusi dari **Hadoop HDFS**, **Apache Spark (SQL & DataFrame API)**, hingga pemodelan **Spark MLlib (`RandomForestClassifier`)** untuk mengklasifikasikan performa akademik mahasiswa berdasarkan data demografis, riwayat asesmen, dan log aktivitas *Virtual Learning Environment* (VLE).

---

## 1. Gambaran Umum & Ketentuan Proyek

Proyek ini mengacu pada **Topik 2: Performa Akademik Mahasiswa** dalam Panduan Proyek Akhir Big Data 2026 dengan arsitektur wajib:

`Sumber Data -> Hadoop HDFS -> Apache Spark -> Spark MLlib -> Evaluasi & Visualisasi -> Draf Artikel Ilmiah`

### Penyesuaian dari Jurnal & Referensi
* **Skala & Teknologi:** Menggantikan pendekatan *single-node* (Excel/Colab/Scikit-learn) dengan klaster terdistribusi **Hadoop HDFS + Apache Spark** via Docker Compose.
* **Jenis Pemodelan:** Mengubah pendekatan regresi IP menjadi **klasifikasi kategori performa akademik** (`RandomForestClassifier`) sesuai Topik 2 Panduan dan karakteristik label pada OULAD.
* **Standar Evaluasi:** Menggunakan metrik klasifikasi (**Accuracy, Precision, Recall, F1-Score, Confusion Matrix**) serta pengukuran **waktu eksekusi** pada eksperimen skala data.

---

## 2. Sumber Dataset & Ketentuan Penilaian Kampus

* **Nama Dataset:** Open University Learning Analytics Dataset (OULAD)
* **Institusi Asal:** **The Open University, United Kingdom (UK)** — universitas pembelajaran jarak jauh terbesar di Inggris.
* **Sumber Resmi:** [UCI Machine Learning Repository (ID 349)](https://archive.ics.uci.edu/dataset/349/open+university+learning+analytics+dataset) / [Open University KMi](https://analyse.kmi.open.ac.uk/open_dataset)
* **Lisensi:** Creative Commons Attribution 4.0 International (**CC BY 4.0**)
* **Skala Data:** 32.593 *course enrollments* (28.785 mahasiswa unik), 7 modul (`AAA`–`GGG`), 22 *presentations* (`B` = mulai Februari, `J` = mulai Oktober), dan **10.655.280 baris log klik VLE**.

### Daftar File CSV (`data/raw/`)

| Nama File | Deskripsi | Ukuran / Skala |
| :--- | :--- | :--- |
| `studentInfo.csv` | Profil demografis mahasiswa & label akhir (`final_result`) | 32.593 baris |
| `studentRegistration.csv` | Tanggal registrasi dan pengunduran diri (`date_unregistration`) | 32.593 baris |
| `assessments.csv` | Metadata tugas (`TMA`, `CMA`, `Exam`), tenggat (`date`), dan bobot (`weight`) | 206 baris |
| `studentAssessment.csv` | Skor pengumpulan tugas mahasiswa (skala 0–100) & tanggal kumpul | 173.912 baris |
| `courses.csv` | Daftar modul, kode presentasi, dan durasi hari | 22 baris |
| `vle.csv` | Daftar materi/aktivitas di VLE (`oucontent`, `forumng`, `quiz`, dll.) | 6.364 baris |
| `studentVle.csv` | Log interaksi harian mahasiswa (`sum_click`) dengan materi VLE | 10.655.280 baris (~432,8 MB) |

### Aturan Penilaian Kampus & Skema Klasifikasi Kelas
Mengikuti sistem evaluasi The Open University pada OULAD:
* **Jenis Evaluasi:** *Tutor Marked Assessment* (**TMA**), *Computer Marked Assessment* (**CMA**), dan **Exam** (TMA + CMA berbobot total 100%, Exam dihitung terpisah berbobot 100%).
* **Ambang Kelulusan Tugas:** Skor **>= 40** dinyatakan lulus (*Pass*), sedangkan skor **< 40** dinyatakan gagal (*Fail*).
* **Label Hasil Akhir (`final_result`):**
  * **Distinction** (9,3%) — Lulus dengan predikat sangat memuaskan.
  * **Pass** (37,9%) — Lulus memenuhi standar.
  * **Fail** (21,6%) — Tidak lulus.
  * **Withdrawn** (31,2%) — Mengundurkan diri sebelum modul selesai.

**Skema Target Klasifikasi yang Digunakan:**
* **Skema Utama (4 Kelas Resmi Kampus):** Memprediksi langsung `final_result` (`Pass`, `Withdrawn`, `Fail`, `Distinction`) menggunakan `StringIndexer`.
* **Skema Pembanding / Biner (*Success* vs *At-Risk*):** Mengelompokkan `Pass` + `Distinction` (47,2%) sebagai `0` (*Success*) dan `Fail` + `Withdrawn` (52,8%) sebagai `1` (*At-Risk*) untuk analisis deteksi dini risiko kegagalan/putus kuliah.

---

## 3. Arsitektur & Struktur Direktori

Struktur proyek disusun secara modular agar alur HDFS, ETL Spark, pemodelan MLlib, dan visualisasi terpisah dengan jelas:

```text
OULAD-Academic-Performance/
├── docker-compose.yml                  # Layanan: namenode, datanode, spark-master, spark-worker
├── requirements.txt                    # Dependensi Python lokal untuk visualisasi (pandas, matplotlib, seaborn)
├── config/
│   └── hadoop/
│       ├── core-site.xml               # Konfigurasi defaultFS hdfs://namenode:9000
│       └── hdfs-site.xml               # Konfigurasi replikasi & direktori namenode/datanode
├── data/
│   └── raw/                            # 7 file CSV mentah OULAD (tidak di-commit jika >100MB)
├── outputs/
│   ├── analysis/                       # Tabel ringkasan CSV hasil ekspor dari HDFS
│   └── visualizations/                 # Grafik PNG (300 DPI) untuk lampiran draf artikel
└── src/
    ├── 01_data_exploration.py          # Verifikasi pembacaan 7 CSV dari HDFS & inspeksi skema
    ├── 02_data_understanding.py        # Minimal 3+ analisis Spark SQL / DataFrame API
    ├── 03_prepare_dataset.py           # Join multi-tabel, feature engineering OULAD, simpan Parquet ke HDFS
    ├── 04_train_random_forest.py       # Pipeline Spark MLlib (RandomForestClassifier) & evaluasi dasar
    ├── 05_experiment_scenarios.py      # Eksperimen perbandingan skenario fitur & skala data (25%, 50%, 100%)
    ├── 06_hyperparameter_tuning.py     # Tuning numTrees & maxDepth dengan CrossValidator / Validation Split
    ├── 07_prediction_analysis.py       # Analisis Confusion Matrix, error per modul, & Feature Importance
    ├── 08_export_visualization_data.py # Ekspor ringkasan agregasi hasil dari HDFS ke CSV lokal
    └── 09_visualize_results.py         # Pembuatan grafik PNG untuk draf artikel ilmiah
```

---

## 4. Alur Pengerjaan & Metodologi

### Tahap 1: Persiapan Infrastruktur & Unggah ke HDFS (`01_data_exploration.py`)
1. Jalankan klaster Hadoop + Spark melalui `docker-compose up -d`.
2. Buat struktur direktori di HDFS:
   * `/oulad/raw/` — menyimpan 7 file CSV mentah.
   * `/oulad/processed/` — menyimpan dataset bersih hasil *join* dalam format **Parquet**.
   * `/oulad/results/` — menyimpan model terlatih, hasil prediksi, dan metrik evaluasi.
3. Unggah seluruh CSV ke `/oulad/raw/` dan buktikan dengan `hdfs dfs -ls /oulad/raw`.
4. Jalankan `01_data_exploration.py` untuk membaca seluruh tabel dari HDFS menggunakan Spark dan mencetak `printSchema()`, jumlah baris, serta jumlah kolom.

### Tahap 2: Analisis Data Eksploratif dengan Spark (`02_data_understanding.py`)
Menggunakan **Spark SQL / DataFrame API** untuk memenuhi syarat minimal 3 analisis:
1. **Analisis Kualitas Data:** Menghitung jumlah *missing values* (seperti `imd_band`, `score`) dan memeriksa duplikasi kunci `(code_module, code_presentation, id_student)`.
2. **Distribusi Performa per Modul:** Menghitung proporsi `Distinction`, `Pass`, `Fail`, dan `Withdrawn` pada masing-masing modul (`AAA`–`GGG`).
3. **Korelasi Aktivitas VLE dengan Kelulusan:** Mengagregasi `sum_click` dari 10,65 juta baris `studentVle.csv` untuk membandingkan rata-rata total klik mahasiswa antar-kategori `final_result`.
4. **Analisis Faktor Risiko Akademik:** Menghitung tingkat kelulusan berdasarkan jumlah percobaan sebelumnya (`num_of_prev_attempts`) dan indeks sosio-ekonomi (`imd_band`).

### Tahap 3: Preprocessing & Rekayasa Fitur OULAD (`03_prepare_dataset.py`)
Menggabungkan 7 tabel relasional OULAD menjadi satu dataset tingkat *enrollment* (`code_module`, `code_presentation`, `id_student`):
* **Fitur Perilaku VLE (dari `studentVle.csv`):** `total_clicks`, `active_days` (jumlah hari unik mengakses VLE), `avg_clicks_per_day`.
* **Fitur Penilaian Kampus (dari `studentAssessment.csv` + `assessments.csv`):**
  * `avg_tma_score`, `avg_cma_score`, `exam_score`
  * `weighted_score` (rata-rata skor tertimbang berdasarkan `weight`)
  * `assessment_pass_rate` (proporsi tugas dengan `score >= 40`)
  * `failed_assessment_count` (jumlah tugas dengan `score < 40`)
  * `late_submission_count` (jumlah pengumpulan dengan `date_submitted > date`)
* **Fitur Demografis & Registrasi (dari `studentInfo.csv` & `studentRegistration.csv`):** `gender`, `region`, `highest_education`, `imd_band`, `age_band`, `num_of_prev_attempts`, `studied_credits`, `disability`, `date_registration`.
* **Pencegahan *Data Leakage*:** Kolom `date_unregistration` **tidak** dimasukkan sebagai fitur latih karena nilai tersebut hanya terisi setelah mahasiswa berstatus `Withdrawn`.
* **Penanganan Nilai Kosong:** Nilai klik/tugas yang kosong akibat mahasiswa tidak pernah mengakses/mengumpulkan diisi `0`; nilai kategorikal kosong pada `imd_band` diisi kategori `"Unknown"`.
* **Output:** Disimpan sebagai **Parquet** ke `hdfs://namenode:9000/oulad/processed/model_dataset`.

### Tahap 4: Pemodelan Spark MLlib & Eksperimen (`04`–`06`)
* **Pipeline MLlib (`04_train_random_forest.py`):**
  1. Pembagian data latih dan uji (**80:20** atau **70:30**, `seed=42`).
  2. `Imputer` (strategi `median`) untuk fitur numerik.
  3. `StringIndexer` + `OneHotEncoder` (`handleInvalid="keep"`) untuk fitur kategorikal.
  4. `VectorAssembler` untuk menggabungkan seluruh fitur menjadi vektor `features`. *(Catatan: `StandardScaler` tidak digunakan karena algoritma berbasis pohon keputusan seperti Random Forest bersifat scale-invariant).*
  5. Pelatihan **`RandomForestClassifier`** dengan `labelCol="label"` dan `featuresCol="features"`.
* **Skenario Eksperimen (`05_experiment_scenarios.py`):**
  * **Eksperimen 1 (Perbandingan Fitur):** Membandingkan model **Demografis Saja** vs **Demografis + Asesmen** vs **Lengkap (Demografis + Asesmen + 10,65 Juta Log VLE)**.
  * **Eksperimen 2 (Skala Data & Waktu Pemrosesan):** Mengukur waktu eksekusi (`detik`) dan perubahan metrik pada **25%**, **50%**, dan **100%** data.
* **Hyperparameter Tuning (`06_hyperparameter_tuning.py`):**
  * Menguji kombinasi `numTrees` (misal `[50, 100]`) dan `maxDepth` (misal `[5, 10, 15]`) menggunakan `ParamGridBuilder` dan `CrossValidator` (3-fold) untuk mendapatkan model terbaik berdasarkan **F1-Score**.

### Tahap 5: Evaluasi, Analisis & Visualisasi (`07`–`09`)
* Menghitung **Accuracy**, **Weighted Precision**, **Weighted Recall**, **F1-Score**, dan **Confusion Matrix** pada data uji.
* Mengekstrak **Feature Importance** dari `RandomForestClassificationModel` untuk mengidentifikasi atribut paling dominan (misal kontribusi `total_clicks`, `assessment_pass_rate`, atau `num_of_prev_attempts`).
* Mengekspor ringkasan ke CSV lokal (`08`) dan menghasilkan grafik PNG 300 DPI (`09`) untuk kebutuhan **Draf Artikel Ilmiah** dan presentasi.

---

## 5. Panduan Eksekusi Singkat

```bash
# 1. Jalankan klaster Hadoop HDFS & Apache Spark
docker-compose up -d

# 2. Buat direktori HDFS & unggah dataset OULAD
docker exec -it namenode hdfs dfs -mkdir -p /oulad/raw /oulad/processed /oulad/results
docker exec -it namenode hdfs dfs -put /data/raw/*.csv /oulad/raw/
docker exec -it namenode hdfs dfs -ls -h /oulad/raw

# 3. Jalankan pipeline Spark secara berurutan
docker exec -it spark-master spark-submit --master spark://spark-master:7077 /app/src/01_data_exploration.py
docker exec -it spark-master spark-submit --master spark://spark-master:7077 /app/src/02_data_understanding.py
docker exec -it spark-master spark-submit --master spark://spark-master:7077 /app/src/03_prepare_dataset.py
docker exec -it spark-master spark-submit --master spark://spark-master:7077 /app/src/04_train_random_forest.py
docker exec -it spark-master spark-submit --master spark://spark-master:7077 /app/src/05_experiment_scenarios.py
docker exec -it spark-master spark-submit --master spark://spark-master:7077 /app/src/06_hyperparameter_tuning.py
docker exec -it spark-master spark-submit --master spark://spark-master:7077 /app/src/07_prediction_analysis.py
docker exec -it spark-master spark-submit --master spark://spark-master:7077 /app/src/08_export_visualization_data.py

# 4. Buat grafik visualisasi di lingkungan lokal
python src/09_visualize_results.py
```

### Dashboard Monitoring (Untuk Bukti Screenshot Artikel)
* **Hadoop NameNode UI:** `http://localhost:9870`
* **Hadoop DataNode UI:** `http://localhost:9864`
* **Spark Master UI:** `http://localhost:8080`
* **Spark Worker UI:** `http://localhost:8081`

---

## 6. Referensi Ilmiah Utama

1. Kuzilek, J., Hlosta, M., & Zdrahal, Z. (2017). *Open University Learning Analytics dataset.* Scientific Data, 4(1), 170171. https://doi.org/10.1038/sdata.2017.171
2. Balabied, S. A. A., & Eid, H. F. (2023). *Utilizing random forest algorithm for early detection of academic underperformance in open learning environments.* PeerJ Computer Science (PMC10703007).
3. Laksono, T. A., & Andriyani, W. (2025). *Perbandingan Apache Airflow dan Apache Spark dalam Proses ETL untuk Memprediksi DropOut dan Keberhasilan Akademik Mahasiswa.* Jurnal Informatika dan Rekayasa Perangkat Lunak, 7(2), 244–250.
4. Apache Spark Documentation. *MLlib: Classification and Regression — Random Forests.*
5. Apache Hadoop Documentation. *HDFS Architecture Guide.*
