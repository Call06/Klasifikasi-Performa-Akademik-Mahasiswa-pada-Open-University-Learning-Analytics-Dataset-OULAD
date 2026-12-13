"""07 - Analisis prediksi: confusion matrix, metrik per kelas, error per modul, feature importance."""

import argparse

from pyspark.ml import PipelineModel
from pyspark.sql import functions as F

from oulad_common import (
    BINARY_CLASS_NAMES,
    MODELS_DIR,
    MULTICLASS_ORDER,
    add_label,
    evaluate_predictions,
    get_spark,
    importance_rows,
    metrics_to_df,
    read_parquet,
    split_train_test,
    write_csv,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="rf_tuned_multiclass")
    parser.add_argument("--target", choices=["binary", "multiclass"], default="multiclass")
    parser.add_argument("--data", type=str, default="oulad_features_full")
    parser.add_argument("--results_name", type=str, default="07_analysis")
    parser.add_argument("--test_fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    spark = get_spark("07_prediction_analysis")
    model = PipelineModel.load(f"{MODELS_DIR}/{args.model}")
    df = add_label(read_parquet(spark, args.data), args.target)
    _, test = split_train_test(df, args.test_fraction, args.seed)
    test = test.cache()
    print(f"Data uji: {test.count():,} baris")

    pred = model.transform(test).cache()
    class_names = (
        BINARY_CLASS_NAMES if args.target == "binary" else MULTICLASS_ORDER
    )
    metrics, per_class, cm_rows = evaluate_predictions(pred, class_names)
    metrics["n_test"] = float(test.count())

    print("=" * 78)
    print("METRIK DATA UJI")
    for key, value in metrics.items():
        print(f"{key:24s}: {value:.4f}")
    print("Per kelas:")
    for row in per_class:
        print(
            f"  {row['class_name']:12s} precision={row['precision']:.4f} "
            f"recall={row['recall']:.4f} f1={row['f1']:.4f} support={row['support']}"
        )

    module_exprs = [
        F.count("*").alias("n"),
        F.round(
            F.avg(
                F.when(F.col("label") == F.col("prediction"), 1.0).otherwise(0.0)
            )
            * 100,
            2,
        ).alias("accuracy_pct"),
        F.round(
            F.avg(
                F.when(F.col("label") != F.col("prediction"), 1.0).otherwise(0.0)
            )
            * 100,
            2,
        ).alias("error_pct"),
    ]
    if args.target == "binary":
        module_exprs += [
            F.sum(
                F.when(
                    (F.col("label") == 1.0) & (F.col("prediction") == 1.0),
                    F.lit(1),
                ).otherwise(F.lit(0))
            ).alias("at_risk_true_positive"),
            F.sum(
                F.when(F.col("label") == 1.0, F.lit(1)).otherwise(F.lit(0))
            ).alias("at_risk_support"),
            F.round(
                F.sum(
                    F.when(
                        (F.col("label") == 1.0) & (F.col("prediction") == 1.0),
                        F.lit(1),
                    ).otherwise(F.lit(0))
                )
                / F.sum(
                    F.when(F.col("label") == 1.0, F.lit(1)).otherwise(F.lit(0))
                )
                * 100,
                2,
            ).alias("at_risk_recall_pct"),
        ]

    module_error = pred.groupBy("code_module").agg(*module_exprs).orderBy("code_module")
    print("Error per modul:")
    module_error.show(truncate=False)

    imp = spark.createDataFrame(importance_rows(model))
    print("Top 15 fitur penting:")
    imp.show(15, truncate=False)

    write_csv(metrics_to_df(spark, f"{args.results_name}_metrics", metrics), f"{args.results_name}_metrics")
    write_csv(spark.createDataFrame(per_class), f"{args.results_name}_per_class")
    write_csv(spark.createDataFrame(cm_rows), f"{args.results_name}_confusion")
    write_csv(module_error, f"{args.results_name}_module_error")
    write_csv(imp, f"{args.results_name}_importance")

    pred.select(
        "code_module",
        "id_student",
        "final_result",
        "label",
        "prediction",
        F.col("probability").cast("string").alias("probability"),
    ).limit(200).write.mode("overwrite").option("header", True).csv(
        f"hdfs://namenode:9000/oulad/results/{args.results_name}_sample"
    )

    test.unpersist()
    pred.unpersist()
    spark.stop()


if __name__ == "__main__":
    main()
