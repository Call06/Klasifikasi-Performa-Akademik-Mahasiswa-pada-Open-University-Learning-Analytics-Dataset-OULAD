"""E02 - EDA label dan sinyal awal pada batas hari 30/60/120."""

from pyspark.sql import functions as F

from early_common import local_outputs, save_json, save_rows_csv
from oulad_common import get_spark, read_raw


def main() -> None:
    spark = get_spark("E02_understand")
    info = read_raw(spark, "studentInfo")
    reg = read_raw(spark, "studentRegistration")
    sa = read_raw(spark, "studentAssessment")
    assessments = read_raw(spark, "assessments")
    svle = read_raw(spark, "studentVle")

    final_dist = info.groupBy("final_result").count().orderBy("final_result")
    binary_dist = (
        info.withColumn(
            "label_at_risk",
            F.when(F.col("final_result").isin("Fail", "Withdrawn"), F.lit(1)).otherwise(
                F.lit(0)
            ),
        )
        .groupBy("label_at_risk")
        .count()
        .orderBy("label_at_risk")
    )
    module_dist = (
        info.groupBy("code_module")
        .agg(
            F.count("*").alias("enrollments"),
            F.round(
                F.avg(
                    F.when(F.col("final_result").isin("Fail", "Withdrawn"), 1.0).otherwise(
                        0.0
                    )
                )
                * 100,
                2,
            ).alias("at_risk_pct"),
        )
        .orderBy("code_module")
    )

    reg_summary = reg.agg(
        F.count("*").alias("n"),
        F.sum(F.col("date_unregistration").isNotNull().cast("int")).alias(
            "unregistered"
        ),
        F.round(F.avg("date_registration"), 2).alias("avg_registration_day"),
    ).first()

    core = assessments.filter(F.col("assessment_type") != "Exam").select(
        "id_assessment", "date"
    )
    scored = sa.join(core, "id_assessment", "inner")
    vle = svle.select("date", "sum_click")

    cutoff_rows = []
    for cutoff in (30, 60, 120):
        early_scores = scored.filter(F.col("date_submitted") <= cutoff)
        early_vle = vle.filter(F.col("date") <= cutoff)
        s = early_scores.agg(
            F.count("*").alias("submissions"),
            F.round(F.avg("score"), 2).alias("avg_score"),
            F.round(
                F.avg((F.col("score") < 40).cast("double")) * 100, 2
            ).alias("below_40_pct"),
        ).first()
        v = early_vle.agg(
            F.count("*").alias("click_rows"),
            F.round(F.avg("sum_click"), 2).alias("avg_daily_clicks"),
        ).first()
        cutoff_rows.append(
            {
                "cutoff_day": cutoff,
                "submissions": int(s["submissions"]),
                "avg_score": float(s["avg_score"] or 0),
                "below_40_pct": float(s["below_40_pct"] or 0),
                "vle_click_rows": int(v["click_rows"]),
                "avg_daily_clicks": float(v["avg_daily_clicks"] or 0),
            }
        )

    final_rows = [
        {"final_result": r["final_result"], "n": int(r["count"])}
        for r in final_dist.collect()
    ]
    binary_rows = [
        {"label_at_risk": int(r["label_at_risk"]), "n": int(r["count"])}
        for r in binary_dist.collect()
    ]
    module_rows = [
        {
            "code_module": r["code_module"],
            "enrollments": int(r["enrollments"]),
            "at_risk_pct": float(r["at_risk_pct"]),
        }
        for r in module_dist.collect()
    ]

    payload = {
        "final_result_distribution": final_rows,
        "binary_label_distribution": binary_rows,
        "module_summary": module_rows,
        "registration": {
            "n": int(reg_summary["n"]),
            "unregistered": int(reg_summary["unregistered"]),
            "avg_registration_day": float(reg_summary["avg_registration_day"] or 0),
        },
        "cutoff_signal": cutoff_rows,
    }
    save_json("early/02_understanding.json", payload)
    save_rows_csv("early/02_final_distribution.csv", final_rows)
    save_rows_csv("early/02_binary_distribution.csv", binary_rows)
    save_rows_csv("early/02_module_summary.csv", module_rows)
    save_rows_csv("early/02_cutoff_signal.csv", cutoff_rows)
    print(f"EDA tersimpan di {local_outputs() / 'early'}")
    spark.stop()


if __name__ == "__main__":
    main()
