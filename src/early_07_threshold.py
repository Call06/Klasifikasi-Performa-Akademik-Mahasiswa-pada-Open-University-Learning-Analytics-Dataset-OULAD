"""E07 - Threshold tuning pada validation dan evaluasi final pada test."""

from early_common import (
    DATASETS,
    THRESHOLDS,
    add_probability,
    apply_threshold,
    binary_metrics,
    choose_threshold,
    evaluate_threshold,
    feature_columns,
    load_json,
    save_json,
    save_rows_csv,
    split_three_way,
    train_model,
)
from oulad_common import MODELS_DIR, add_label, get_spark, importance_rows, read_parquet


def main() -> None:
    spark = get_spark("E07_threshold")
    choice = load_json("early/06_weight_choice.json") or {"weighted": True}
    weighted = bool(choice.get("weighted", True))

    df = add_label(read_parquet(spark, DATASETS["d60"]), "binary").cache()
    num_cols, cat_cols = feature_columns(df)
    train, val, test = split_three_way(df)

    tuned_model = train_model(train, num_cols, cat_cols, weighted=weighted)
    val_scored = add_probability(tuned_model.transform(val))
    best, sweep = choose_threshold(val_scored, min_recall=0.0)
    threshold = float(best["threshold"])
    print("=" * 78)
    print(f"Threshold terbaik: {threshold:.2f} | val at-risk F1={best['at_risk_f1']:.4f} "
          f"recall={best['at_risk_recall']:.4f}")

    save_rows_csv("early/07_threshold_sweep.csv", [{"threshold": r["threshold"],
                                                    "at_risk_f1": round(r["at_risk_f1"], 4),
                                                    "at_risk_precision": round(r["at_risk_precision"], 4),
                                                    "at_risk_recall": round(r["at_risk_recall"], 4),
                                                    "accuracy": round(r["accuracy"], 4)} for r in sweep])

    final_train = train.unionAll(val)
    final_model = train_model(final_train, num_cols, cat_cols, weighted=weighted)
    final_model.write().overwrite().save(f"{MODELS_DIR}/early_rf_d60_final")

    test_scored = add_probability(final_model.transform(test))
    default_metrics = binary_metrics(test_scored)
    tuned_metrics = evaluate_threshold(test_scored, threshold)
    default_metrics.pop("auc", None)
    tuned_metrics.pop("auc", None)

    confusion = [
        {
            "label": int(r["label"]),
            "prediction": int(r["threshold_prediction"]),
            "count": int(r["count"]),
        }
        for r in apply_threshold(test_scored, threshold)
        .groupBy("label", "threshold_prediction")
        .count()
        .orderBy("label", "threshold_prediction")
        .collect()
    ]

    summary = {
        "dataset": DATASETS["d60"],
        "weighted": weighted,
        "threshold": threshold,
        "selection_metric": "at_risk_f1 pada validation",
        "default_0_5_test": default_metrics,
        "tuned_test": tuned_metrics,
        "confusion_tuned": confusion,
    }
    save_json("early/07_final_model.json", summary)
    save_rows_csv("early/07_test_metrics.csv", [
        {"model": "default_0.5", **{k: v for k, v in default_metrics.items()}},
        {"model": "tuned", **{k: v for k, v in tuned_metrics.items()}},
    ])
    save_rows_csv("early/07_confusion_tuned.csv", confusion)
    save_rows_csv("early/07_final_importance.csv", importance_rows(final_model))

    print(f"Test default 0.50: accuracy={default_metrics['accuracy']:.4f} "
          f"at-risk F1={default_metrics['at_risk_f1']:.4f} recall={default_metrics['at_risk_recall']:.4f}")
    print(f"Test tuned {threshold:.2f}: accuracy={tuned_metrics['accuracy']:.4f} "
          f"at-risk F1={tuned_metrics['at_risk_f1']:.4f} recall={tuned_metrics['at_risk_recall']:.4f}")

    df.unpersist()
    spark.stop()


if __name__ == "__main__":
    main()
