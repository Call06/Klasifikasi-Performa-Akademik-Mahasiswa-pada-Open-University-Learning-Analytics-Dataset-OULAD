"""E04 - Tiga query Spark SQL untuk profil risiko pada dataset dini."""

from __future__ import annotations

from pyspark.sql import functions as F

from early_common import save_rows_csv
from oulad_common import get_spark, read_parquet


def collect_rows(df) -> list[dict]:
    return [
        {k: float(v) if isinstance(v, float) else v for k, v in r.asDict().items()}
        for r in df.collect()
    ]


def main() -> None:
    spark = get_spark("E04_spark_sql")
    available = []
    for key, name in (("d30", "oulad_features_d30"), ("d60", "oulad_features_d60"),
                      ("d120", "oulad_features_d120"), ("full", "oulad_features_full")):
        try:
            read_parquet(spark, name).createOrReplaceTempView(f"features_{key}")
            available.append(key)
        except Exception:
            print(f"(skip) {name} belum tersedia")

    parts = [
        f"SELECT '{key}' AS dataset, final_result, label_at_risk, COUNT(*) AS n "
        f"FROM features_{key} GROUP BY final_result, label_at_risk"
        for key in available
    ]
    if not parts:
        raise RuntimeError("Tidak ada dataset Parquet untuk Spark SQL")
    q1 = spark.sql(" UNION ALL ".join(parts) + " ORDER BY dataset, label_at_risk, final_result")
    if "d60" not in available:
        print("(skip) Q2/Q3 membutuhkan features_d60")
        save_rows_csv("early/04_q1_label_distribution.csv", collect_rows(q1))
        spark.stop()
        return
    q2 = spark.sql(
        """
        SELECT code_module, code_presentation, COUNT(*) AS enrollments,
               ROUND(AVG(label_at_risk), 4) AS at_risk_rate,
               ROUND(AVG(assessment_completion), 4) AS avg_assessment_completion,
               ROUND(AVG(log_total_clicks), 4) AS avg_log_clicks
        FROM features_d60
        GROUP BY code_module, code_presentation
        ORDER BY at_risk_rate DESC
        """
    )
    q3 = spark.sql(
        """
        SELECT code_module, id_student, final_result,
               ROUND(weighted_score, 2) AS weighted_score,
               ROUND(assessment_completion, 4) AS assessment_completion,
               total_clicks, recency_days
        FROM features_d60
        WHERE label_at_risk = 1
        ORDER BY weighted_score ASC, total_clicks ASC
        LIMIT 25
        """
    )

    for label, df, out in (
        ("Q1 distribusi label", q1, "early/04_q1_label_distribution.csv"),
        ("Q2 profil modul d60", q2, "early/04_q2_module_profile.csv"),
        ("Q3 mahasiswa berisiko d60", q3, "early/04_q3_at_risk_students.csv"),
    ):
        print("=" * 78)
        print(label)
        df.show(25, truncate=False)
        save_rows_csv(out, collect_rows(df))
    spark.stop()


if __name__ == "__main__":
    main()
