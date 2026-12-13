"""02 - Analisis eksploratif dengan Spark SQL / DataFrame API (minimal 3 analisis)."""

from pyspark.sql import Window
from pyspark.sql import functions as F

from oulad_common import get_spark, read_raw, write_csv


def main() -> None:
    spark = get_spark("02_data_understanding")

    info = read_raw(spark, "studentInfo").cache()
    reg = read_raw(spark, "studentRegistration")
    ass = read_raw(spark, "assessments").cache()
    sa = read_raw(spark, "studentAssessment")
    vle = read_raw(spark, "vle")
    svle = read_raw(spark, "studentVle")

    info = info.withColumn(
        "success",
        F.when(F.col("final_result").isin("Pass", "Distinction"), F.lit(1)).otherwise(
            F.lit(0)
        ),
    )

    # ---------- Analisis 1: distribusi hasil akhir ----------
    overall = info.groupBy("final_result").agg(F.count("*").alias("count"))
    total = info.count()
    overall = (
        overall.withColumn("pct", F.round(F.col("count") / total * 100, 2))
        .orderBy(F.col("count").desc())
    )

    by_module = info.groupBy("code_module", "final_result").agg(
        F.count("*").alias("count")
    )
    w = Window.partitionBy("code_module")
    by_module = (
        by_module.withColumn("pct", F.round(F.col("count") / F.sum("count").over(w) * 100, 2))
        .orderBy("code_module", "final_result")
    )

    print("=" * 78)
    print("ANALISIS 1 - Distribusi final_result keseluruhan")
    overall.show(truncate=False)
    print("Distribusi final_result per modul")
    by_module.show(42, truncate=False)

    # ---------- Analisis 2: aktivitas VLE per tipe ----------
    svle_type = svle.join(
        F.broadcast(vle.select("id_site", "activity_type")), "id_site", "inner"
    )
    vle_activity = (
        svle_type.groupBy("activity_type")
        .agg(
            F.sum("sum_click").alias("total_clicks"),
            F.countDistinct("id_student").alias("students"),
            F.countDistinct("id_student", "date").alias("student_days"),
            F.countDistinct("id_site").alias("sites"),
        )
        .withColumn(
            "clicks_per_student",
            F.round(F.col("total_clicks") / F.col("students"), 2),
        )
        .withColumn(
            "clicks_per_student_day",
            F.round(F.col("total_clicks") / F.col("student_days"), 2),
        )
        .orderBy(F.col("total_clicks").desc())
    )

    print("=" * 78)
    print("ANALISIS 2 - Aktivitas VLE per activity_type")
    vle_activity.show(25, truncate=False)

    # ---------- Analisis 3: riwayat percobaan & IMD band ----------
    prev = (
        info.groupBy("num_of_prev_attempts")
        .agg(
            F.count("*").alias("students"),
            F.round(F.avg("success") * 100, 2).alias("success_rate_pct"),
        )
        .orderBy("num_of_prev_attempts")
    )

    imd = (
        info.groupBy("imd_band")
        .agg(
            F.count("*").alias("students"),
            F.round(F.avg("success") * 100, 2).alias("success_rate_pct"),
        )
        .orderBy("imd_band")
    )

    print("=" * 78)
    print("ANALISIS 3 - Tingkat keberhasilan berdasarkan percobaan sebelumnya")
    prev.show(truncate=False)
    print("Tingkat keberhasilan berdasarkan IMD band")
    imd.show(truncate=False)

    # ---------- Analisis 4: asesmen ----------
    sa_ass = sa.join(ass, "id_assessment", "inner")
    assess_type = (
        sa_ass.groupBy("assessment_type")
        .agg(
            F.count("*").alias("submissions"),
            F.round(F.avg("score"), 2).alias("avg_score"),
            F.round(
                F.avg(
                    F.when(
                        F.col("score") >= 40, F.lit(1.0)
                    ).otherwise(F.lit(0.0))
                )
                * 100,
                2,
            ).alias("pass_rate_pct"),
            F.round(
                F.avg(
                    F.when(
                        F.col("date").isNotNull(),
                        F.when(
                            F.col("date_submitted") > F.col("date"),
                            F.lit(1.0),
                        ).otherwise(F.lit(0.0)),
                    )
                )
                * 100,
                2,
            ).alias("late_rate_pct"),
        )
        .orderBy(F.col("submissions").desc())
    )

    assess_module = (
        sa_ass.groupBy("code_module", "assessment_type")
        .agg(
            F.count("*").alias("submissions"),
            F.round(F.avg("score"), 2).alias("avg_score"),
        )
        .orderBy("code_module", "assessment_type")
    )

    print("=" * 78)
    print("ANALISIS 4 - Asesmen per tipe")
    assess_type.show(truncate=False)
    print("Asesmen per modul dan tipe")
    assess_module.show(50, truncate=False)

    # ---------- Analisis 5: waktu registrasi ----------
    reg_info = info.join(
        reg.select("code_module", "code_presentation", "id_student", "date_registration"),
        ["code_module", "code_presentation", "id_student"],
        "left",
    ).withColumn("days_before_start", -F.col("date_registration"))

    reg_bucket = (
        reg_info.withColumn(
            "registration_bucket",
            F.when(F.col("days_before_start") > 90, "> 90 hari")
            .when(F.col("days_before_start") > 30, "31-90 hari")
            .when(F.col("days_before_start") >= 0, "0-30 hari")
            .when(F.col("days_before_start").isNotNull(), "setelah mulai")
            .otherwise("tidak diketahui"),
        )
        .groupBy("registration_bucket")
        .agg(
            F.count("*").alias("students"),
            F.round(F.avg("success") * 100, 2).alias("success_rate_pct"),
        )
        .orderBy("registration_bucket")
    )

    reg_result = (
        reg_info.groupBy("final_result")
        .agg(
            F.round(F.avg("days_before_start"), 1).alias("avg_days_before_start"),
            F.expr("percentile_approx(days_before_start, 0.5)").alias(
                "median_days_before_start"
            ),
        )
        .orderBy("final_result")
    )

    print("=" * 78)
    print("ANALISIS 5 - Waktu registrasi vs hasil")
    reg_bucket.show(truncate=False)
    reg_result.show(truncate=False)

    write_csv(overall, "02_result_overall")
    write_csv(by_module, "02_result_by_module")
    write_csv(vle_activity, "02_vle_activity")
    write_csv(prev, "02_prev_attempts")
    write_csv(imd, "02_imd_band")
    write_csv(assess_type, "02_assessment_type")
    write_csv(assess_module, "02_assessment_module")
    write_csv(reg_bucket, "02_registration_bucket")
    write_csv(reg_result, "02_registration_result")

    spark.stop()


if __name__ == "__main__":
    main()
