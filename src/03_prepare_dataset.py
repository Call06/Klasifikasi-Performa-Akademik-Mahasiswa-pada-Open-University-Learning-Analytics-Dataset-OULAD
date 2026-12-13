"""03 - Rekayasa fitur: join 7 tabel, agregasi VLE/asesmen, simpan Parquet ke HDFS."""

import argparse

from pyspark.sql import functions as F

from oulad_common import (
    ALL_FEATURES,
    build_features,
    get_spark,
    missing_summary,
    save_features,
    write_csv,
)

FEATURE_DOCS = {
    "gender": ("kategorikal", "Jenis kelamin mahasiswa"),
    "region": ("kategorikal", "Wilayah tempat tinggal"),
    "highest_education": ("kategorikal", "Pendidikan tertinggi saat masuk"),
    "imd_band": ("kategorikal", "Indeks Multiple Deprivation"),
    "age_band": ("kategorikal", "Kelompok usia"),
    "disability": ("kategorikal", "Status disabilitas"),
    "code_module": ("kategorikal", "Kode modul"),
    "num_of_prev_attempts": ("numerik", "Jumlah percobaan modul sebelumnya"),
    "studied_credits": ("numerik", "Total kredit yang ditempuh"),
    "registration_days_before_start": ("numerik", "Hari registrasi sebelum perkuliahan"),
    "module_presentation_length": ("numerik", "Durasi modul (hari)"),
    "expected_assessments": ("numerik", "Jumlah asesmen TMA/CMA yang jatuh tempo sampai cutoff"),
    "assessments_submitted": ("numerik", "Jumlah asesmen yang dikumpulkan sampai cutoff"),
    "assessment_completion": ("numerik", "Rasio asesmen dikumpulkan terhadap yang jatuh tempo"),
    "avg_tma_score": ("numerik", "Rata-rata skor TMA sampai cutoff"),
    "avg_cma_score": ("numerik", "Rata-rata skor CMA sampai cutoff"),
    "avg_assessment_score": ("numerik", "Rata-rata skor seluruh asesmen"),
    "weighted_score": ("numerik", "Rata-rata skor berbobot (bobot dinormalisasi per presentasi)"),
    "assessment_pass_rate": ("numerik", "Proporsi asesmen dengan skor >= 40"),
    "failed_assessment_count": ("numerik", "Jumlah asesmen dengan skor < 40"),
    "late_submission_count": ("numerik", "Jumlah pengumpulan melewati tenggat"),
    "late_submission_ratio": ("numerik", "Proporsi pengumpulan terlambat"),
    "days_before_deadline_avg": ("numerik", "Rata-rata hari pengumpulan sebelum tenggat"),
    "max_score": ("numerik", "Skor asesmen tertinggi"),
    "min_score": ("numerik", "Skor asesmen terendah"),
    "score_stddev": ("numerik", "Simpangan baku skor asesmen"),
    "banked_count": ("numerik", "Jumlah asesmen yang di-bank"),
    "total_clicks": ("numerik", "Total klik VLE sampai cutoff"),
    "log_total_clicks": ("numerik", "log(1 + total_clicks)"),
    "active_days": ("numerik", "Jumlah hari aktif di VLE"),
    "unique_sites": ("numerik", "Jumlah materi VLE unik yang diakses"),
    "max_site_day_clicks": ("numerik", "Klik maksimum pada satu materi dalam sehari"),
    "first_activity_day": ("numerik", "Hari pertama aktivitas VLE"),
    "last_activity_day": ("numerik", "Hari terakhir aktivitas VLE"),
    "clicks_per_active_day": ("numerik", "Rata-rata klik per hari aktif"),
    "activity_span": ("numerik", "Rentang hari antara aktivitas pertama dan terakhir"),
    "recency_days": ("numerik", "Jarak hari dari aktivitas terakhir ke akhir observasi"),
    "clicks_first_30d": ("numerik", "Klik pada 30 hari pertama"),
    "active_days_first_30d": ("numerik", "Hari aktif pada 30 hari pertama"),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cutoff_day", type=int, default=None)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--sample_fraction", type=float, default=1.0)
    parser.add_argument("--include_exam", action="store_true")
    args = parser.parse_args()

    if args.output is None:
        args.output = (
            f"oulad_features_d{args.cutoff_day}"
            if args.cutoff_day is not None
            else "oulad_features_full"
        )

    spark = get_spark(f"03_prepare_dataset_{args.output}")
    print(
        f"Membangun fitur | cutoff={args.cutoff_day} | "
        f"sample={args.sample_fraction} | include_exam={args.include_exam}"
    )

    out = build_features(
        spark,
        cutoff_day=args.cutoff_day,
        sample_fraction=args.sample_fraction,
        include_exam=args.include_exam,
    ).cache()
    n = out.count()

    print("=" * 78)
    print(f"Dataset fitur: {n:,} baris x {len(out.columns)} kolom")
    out.printSchema()

    print("Distribusi final_result:")
    out.groupBy("final_result").count().orderBy(F.col("count").desc()).show(
        truncate=False
    )
    print("Distribusi target biner (0=Success, 1=At-Risk):")
    out.groupBy("label_at_risk").count().orderBy("label_at_risk").show(
        truncate=False
    )

    print("Cakupan aktivitas:")
    out.agg(
        F.round(F.avg(F.when(F.col("total_clicks") > 0, 1.0).otherwise(0.0)) * 100, 2).alias(
            "pct_with_vle"
        ),
        F.round(
            F.avg(F.when(F.col("assessments_submitted") > 0, 1.0).otherwise(0.0))
            * 100,
            2,
        ).alias("pct_with_assessment"),
        F.round(F.avg("total_clicks"), 2).alias("avg_clicks"),
        F.round(F.avg("assessments_submitted"), 2).alias("avg_assessments"),
    ).show(truncate=False)

    print("Contoh baris:")
    out.select(
        "code_module",
        "id_student",
        "final_result",
        "total_clicks",
        "assessments_submitted",
        "avg_assessment_score",
        "weighted_score",
        "active_days",
    ).show(5, truncate=False)

    save_features(out, args.output)

    feature_cols = [c for c in ALL_FEATURES if c in out.columns]
    if args.include_exam:
        feature_cols += ["exam_score", "exam_entries"]
    docs = [
        {
            "feature": c,
            "type": FEATURE_DOCS.get(c, ("numerik", "Fitur turunan"))[0],
            "description": FEATURE_DOCS.get(c, ("numerik", "Fitur turunan"))[1],
        }
        for c in feature_cols
    ]
    write_csv(spark.createDataFrame(docs), "03_feature_dictionary")
    write_csv(
        missing_summary(out, "features").filter("missing > 0"),
        "03_feature_missing",
    )

    print(f"Parquet tersimpan di hdfs://namenode:9000/oulad/processed/{args.output}")
    out.unpersist()
    spark.stop()


if __name__ == "__main__":
    main()
