"""E09 - Prediksi data uji dan ekspor predictions.json / evaluation_summary.json."""

from pyspark.ml import PipelineModel
from pyspark.sql import functions as F

from early_common import (
    DATASETS,
    add_probability,
    apply_threshold,
    binary_metrics,
    load_json,
    local_outputs,
    save_json,
    save_rows_csv,
    split_three_way,
)
from oulad_common import BINARY_CLASS_NAMES, MODELS_DIR, RESULTS_DIR, add_label, get_spark, read_parquet


def main() -> None:
    spark = get_spark("E09_predict_export")
    final_info = load_json("early/07_final_model.json")
    if final_info is None:
        raise RuntimeError("Jalankan E07 terlebih dahulu")
    threshold = float(final_info["threshold"])

    model = PipelineModel.load(f"{MODELS_DIR}/early_rf_d60_final")
    df = add_label(read_parquet(spark, DATASETS["d60"]), "binary").cache()
    _, _, test = split_three_way(df)

    scored = apply_threshold(add_probability(model.transform(test)), threshold).cache()
    metrics = binary_metrics(scored, prediction_col="threshold_prediction", with_auc=True)

    rows = [
        {
            "code_module": r["code_module"],
            "code_presentation": r["code_presentation"],
            "id_student": int(r["id_student"]),
            "final_result": r["final_result"],
            "actual": BINARY_CLASS_NAMES[int(r["label"])],
            "predicted": BINARY_CLASS_NAMES[int(r["threshold_prediction"])],
            "label": int(r["label"]),
            "prediction": int(r["threshold_prediction"]),
            "at_risk_probability": round(float(r["at_risk_probability"]), 6),
        }
        for r in scored.select(
            "code_module", "code_presentation", "id_student", "final_result",
            "label", "threshold_prediction", "at_risk_probability",
        ).collect()
    ]

    save_json("early/predictions.json", {
        "dataset": DATASETS["d60"],
        "threshold": threshold,
        "n": len(rows),
        "predictions": rows,
    })
    save_rows_csv("early/predictions.csv", rows)

    module_rows = [
        {
            "code_module": r["code_module"],
            "n": int(r["n"]),
            "accuracy_pct": round(float(r["accuracy"] or 0) * 100, 2),
            "at_risk_recall_pct": round(
                100.0 * int(r["tp"] or 0) / int(r["support"] or 1), 2
            ),
            "at_risk_support": int(r["support"] or 0),
        }
        for r in scored.groupBy("code_module").agg(
            F.count("*").alias("n"),
            F.avg((F.col("label") == F.col("threshold_prediction")).cast("double")).alias("accuracy"),
            F.sum(
                F.when(
                    (F.col("label") == 1) & (F.col("threshold_prediction") == 1), 1
                ).otherwise(F.lit(0))
            ).alias("tp"),
            F.sum(F.when(F.col("label") == 1, 1).otherwise(F.lit(0))).alias("support"),
        ).orderBy("code_module").collect()
    ]
    save_rows_csv("early/09_module_error.csv", module_rows)

    evaluation = {
        **final_info,
        "prediction_export": {
            "path": str(local_outputs() / "early" / "predictions.json"),
            "rows": len(rows),
            "threshold": threshold,
            "test_accuracy": round(metrics["accuracy"], 4),
            "test_at_risk_f1": round(metrics["at_risk_f1"], 4),
            "test_at_risk_recall": round(metrics["at_risk_recall"], 4),
            "test_auc": round(metrics["auc"], 4),
        },
    }
    save_json("early/evaluation_summary.json", evaluation)

    scored.select(
        "code_module", "id_student", "final_result", "label",
        "threshold_prediction", F.col("at_risk_probability").cast("string").alias("probability"),
    ).limit(200).write.mode("overwrite").option("header", True).csv(
        f"{RESULTS_DIR}/early_prediction_sample"
    )

    print(f"Prediksi: {len(rows):,} baris | accuracy={metrics['accuracy']:.4f} "
          f"at-risk F1={metrics['at_risk_f1']:.4f} recall={metrics['at_risk_recall']:.4f}")
    df.unpersist()
    scored.unpersist()
    spark.stop()


if __name__ == "__main__":
    main()
