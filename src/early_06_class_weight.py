"""E06 - Perbandingan Random Forest tanpa dan dengan weightCol pada d60."""

from __future__ import annotations

from pyspark.sql import functions as F

from early_common import (
    DATASETS,
    add_probability,
    binary_metrics,
    feature_columns,
    save_json,
    save_rows_csv,
    split_three_way,
    train_model,
)
from oulad_common import MODELS_DIR, add_label, get_spark, read_parquet


def confusion_rows(df, prediction_col: str) -> list[dict]:
    rows = df.groupBy("label", prediction_col).count().orderBy("label", prediction_col)
    return [
        {
            "label": int(r["label"]),
            "prediction": int(r[prediction_col]),
            "count": int(r["count"]),
        }
        for r in rows.collect()
    ]


def main() -> None:
    spark = get_spark("E06_class_weight")
    df = add_label(read_parquet(spark, DATASETS["d60"]), "binary").cache()
    num_cols, cat_cols = feature_columns(df)
    train, val, test = split_three_way(df)

    results = []
    for weighted in (False, True):
        name = "weighted" if weighted else "unweighted"
        model = train_model(train, num_cols, cat_cols, weighted=weighted)
        val_metrics = binary_metrics(add_probability(model.transform(val)))
        test_pred = add_probability(model.transform(test))
        test_metrics = binary_metrics(test_pred)
        row = {
            "model": name,
            "weighted": int(weighted),
            "val_accuracy": round(val_metrics["accuracy"], 4),
            "val_auc": round(val_metrics["auc"], 4),
            "val_at_risk_precision": round(val_metrics["at_risk_precision"], 4),
            "val_at_risk_recall": round(val_metrics["at_risk_recall"], 4),
            "val_at_risk_f1": round(val_metrics["at_risk_f1"], 4),
            "test_accuracy": round(test_metrics["accuracy"], 4),
            "test_auc": round(test_metrics["auc"], 4),
            "test_at_risk_precision": round(test_metrics["at_risk_precision"], 4),
            "test_at_risk_recall": round(test_metrics["at_risk_recall"], 4),
            "test_at_risk_f1": round(test_metrics["at_risk_f1"], 4),
            "test_weighted_f1": round(test_metrics["weighted_f1"], 4),
        }
        results.append(row)
        save_rows_csv(f"early/06_confusion_{name}.csv", confusion_rows(test_pred, "prediction"))
        if weighted:
            model.write().overwrite().save(f"{MODELS_DIR}/early_rf_d60_weighted")
        print(f"{name:12s} val_f1={row['val_at_risk_f1']:.4f} "
              f"test_f1={row['test_at_risk_f1']:.4f} test_recall={row['test_at_risk_recall']:.4f}")

    winner = max(results, key=lambda r: (r["val_at_risk_f1"], r["val_at_risk_recall"]))
    save_rows_csv("early/06_class_weight_comparison.csv", results)
    save_json(
        "early/06_weight_choice.json",
        {
            "selected": winner["model"],
            "weighted": bool(winner["weighted"]),
            "selection_metric": "at_risk_f1 pada validation",
            "selection_score": winner["val_at_risk_f1"],
            "models": results,
        },
    )
    print(f"Model terpilih: {winner['model']}")
    df.unpersist()
    spark.stop()


if __name__ == "__main__":
    main()
