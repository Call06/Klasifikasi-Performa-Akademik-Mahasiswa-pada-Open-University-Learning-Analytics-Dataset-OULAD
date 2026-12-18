"""E08 - Uji skalabilitas training dengan replikasi data 1x/5x/10x."""

import time
from functools import reduce

from pyspark.sql import DataFrame

from early_common import (
    DATASETS,
    add_probability,
    binary_metrics,
    feature_columns,
    load_json,
    save_json,
    save_rows_csv,
    split_three_way,
    train_model,
)
from oulad_common import add_label, get_spark, read_parquet


def multiply(df: DataFrame, factor: int) -> DataFrame:
    if factor == 1:
        return df
    return reduce(lambda acc, _: acc.unionAll(df), range(1, factor), df)


def main() -> None:
    spark = get_spark("E08_scalability")
    choice = load_json("early/06_weight_choice.json") or {"weighted": True}
    final = load_json("early/07_final_model.json") or {}
    weighted = bool(choice.get("weighted", True))

    df = add_label(read_parquet(spark, DATASETS["d60"]), "binary").cache()
    num_cols, cat_cols = feature_columns(df)
    train, _, test = split_three_way(df)
    rows = []

    for factor in (1, 5, 10):
        scaled_train = multiply(train, factor).cache()
        scaled_test = multiply(test, factor).cache()
        n_train = scaled_train.count()
        n_test = scaled_test.count()

        t0 = time.perf_counter()
        model = train_model(
            scaled_train, num_cols, cat_cols,
            weighted=weighted,
        )
        train_seconds = time.perf_counter() - t0
        metrics = binary_metrics(add_probability(model.transform(scaled_test)))
        row = {
            "factor": f"{factor}x",
            "train_rows": n_train,
            "test_rows": n_test,
            "train_seconds": round(train_seconds, 2),
            "accuracy": round(metrics["accuracy"], 4),
            "auc": round(metrics["auc"], 4),
            "at_risk_f1": round(metrics["at_risk_f1"], 4),
            "at_risk_recall": round(metrics["at_risk_recall"], 4),
        }
        rows.append(row)
        print(f"{factor}x | train={n_train:,} | {train_seconds:.2f}s | "
              f"accuracy={row['accuracy']:.4f} at_risk_f1={row['at_risk_f1']:.4f}")
        scaled_train.unpersist()
        scaled_test.unpersist()

    save_rows_csv("early/08_scalability.csv", rows)
    save_json("early/08_scalability.json", {
        "weighted": weighted,
        "threshold": final.get("threshold"),
        "replication": "dataset d60, split tetap, replikasi utuh train/test",
        "results": rows,
    })
    df.unpersist()
    spark.stop()


if __name__ == "__main__":
    main()
