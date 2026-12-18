"""E05 - Baseline Random Forest pada d60 dan perbandingan cutoff d30/d60/d120/full."""

import argparse

from early_common import (
    DATASETS,
    add_probability,
    binary_metrics,
    feature_columns,
    fingerprint,
    print_fingerprint,
    save_json,
    save_rows_csv,
    split_three_way,
    train_model,
)
from oulad_common import MODELS_DIR, add_label, get_spark, importance_rows, read_parquet


def prepare(df):
    data = add_label(df, "binary").cache()
    train, val, test = split_three_way(data)
    return data, train, val, test


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_key", default="d60")
    parser.add_argument("--num_trees", type=int, default=100)
    parser.add_argument("--max_depth", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip_cutoff_comparison", action="store_true")
    args = parser.parse_args()

    spark = get_spark("E05_train")
    df = read_parquet(spark, DATASETS[args.data_key])
    num_cols, cat_cols = feature_columns(df)
    data, train, val, test = prepare(df)
    for name, part in (("train", train), ("val", val), ("test", test)):
        print_fingerprint(name, fingerprint(part))

    model = train_model(
        train,
        num_cols,
        cat_cols,
        seed=args.seed,
        num_trees=args.num_trees,
        max_depth=args.max_depth,
    )
    model.write().overwrite().save(f"{MODELS_DIR}/early_rf_{args.data_key}")
    pred = add_probability(model.transform(test))
    metrics = binary_metrics(pred)
    print("=" * 78)
    print(f"BASELINE {args.data_key} (data uji)")
    for key, value in metrics.items():
        print(f"{key:24s}: {value:.4f}" if isinstance(value, float) else f"{key:24s}: {value}")

    save_json(
        "early/05_baseline.json",
        {
            "dataset": DATASETS[args.data_key],
            "config": {
                "num_trees": args.num_trees,
                "max_depth": args.max_depth,
                "seed": args.seed,
                "weighted": False,
            },
            "test_metrics": metrics,
            "split_fingerprints": {
                "train": fingerprint(train),
                "val": fingerprint(val),
                "test": fingerprint(test),
            },
        },
    )
    save_rows_csv(
        "early/05_baseline_metrics.csv",
        [{"metric": k, "value": v} for k, v in metrics.items()],
    )
    save_rows_csv("early/05_baseline_importance.csv", importance_rows(model))

    if not args.skip_cutoff_comparison:
        comparison = []
        for key in ("d30", "d60", "d120", "full"):
            try:
                cutoff_df = read_parquet(spark, DATASETS[key])
            except Exception:
                print(f"(skip) {DATASETS[key]} belum tersedia")
                continue
            num, cat = feature_columns(cutoff_df)
            cutoff_data, cutoff_train, _, cutoff_test = prepare(cutoff_df)
            cutoff_model = train_model(
                cutoff_train, num, cat, seed=args.seed,
                num_trees=args.num_trees, max_depth=args.max_depth,
            )
            cutoff_pred = add_probability(cutoff_model.transform(cutoff_test))
            m = binary_metrics(cutoff_pred)
            comparison.append(
                {
                    "dataset": key,
                    "cutoff_day": 30 if key == "d30" else 60 if key == "d60" else 120 if key == "d120" else "full",
                    "test_rows": m["n"],
                    "accuracy": round(m["accuracy"], 4),
                    "auc": round(m["auc"], 4),
                    "at_risk_precision": round(m["at_risk_precision"], 4),
                    "at_risk_recall": round(m["at_risk_recall"], 4),
                    "at_risk_f1": round(m["at_risk_f1"], 4),
                    "weighted_f1": round(m["weighted_f1"], 4),
                }
            )
            print(f"Cutoff {key:5s}: accuracy={m['accuracy']:.4f} "
                  f"at_risk_f1={m['at_risk_f1']:.4f} auc={m['auc']:.4f}")
            cutoff_data.unpersist()
        save_rows_csv("early/05_cutoff_comparison.csv", comparison)
        save_json("early/05_cutoff_comparison.json", {"results": comparison})

    data.unpersist()
    spark.stop()


if __name__ == "__main__":
    main()
