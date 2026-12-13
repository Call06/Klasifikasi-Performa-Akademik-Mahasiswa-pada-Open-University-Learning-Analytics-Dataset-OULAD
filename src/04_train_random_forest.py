"""04 - Pelatihan baseline Random Forest Spark MLlib dengan split sadar-mahasiswa."""

import argparse

from pyspark.sql import functions as F

from oulad_common import (
    ASSESS_NUM,
    BINARY_CLASS_NAMES,
    DEMO_CAT,
    DEMO_NUM,
    MODELS_DIR,
    MULTICLASS_ORDER,
    VLE_NUM,
    add_class_weight,
    add_label,
    build_pipeline,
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
    parser.add_argument("--data", type=str, default="oulad_features_full")
    parser.add_argument("--target", choices=["binary", "multiclass"], default="binary")
    parser.add_argument("--num_trees", type=int, default=100)
    parser.add_argument("--max_depth", type=int, default=10)
    parser.add_argument("--impurity", type=str, default="gini")
    parser.add_argument("--weighted", action="store_true")
    parser.add_argument("--test_fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model_name", type=str, default=None)
    parser.add_argument("--results_name", type=str, default=None)
    args = parser.parse_args()

    model_name = args.model_name or f"rf_baseline_{args.target}"
    results_name = args.results_name or f"04_baseline_{args.target}"

    spark = get_spark(f"04_train_{args.target}")
    df = read_parquet(spark, args.data)
    df = add_label(df, args.target)

    cat_cols = [c for c in DEMO_CAT if c in df.columns]
    num_cols = [
        c for c in DEMO_NUM + ASSESS_NUM + VLE_NUM if c in df.columns
    ]
    if "exam_score" in df.columns:
        num_cols += ["exam_score", "exam_entries"]

    train, test = split_train_test(df, args.test_fraction, args.seed)
    overlap = (
        train.select("id_student")
        .intersect(test.select("id_student"))
        .count()
    )
    print(f"Train={train.count():,} | Test={test.count():,} | overlap id_student={overlap}")
    if overlap:
        raise RuntimeError("Split bocor: ada id_student di train dan test")

    print("Distribusi label train:")
    train.groupBy("label").count().orderBy("label").show()
    print("Distribusi label test:")
    test.groupBy("label").count().orderBy("label").show()

    weight_col = None
    if args.weighted:
        train = add_class_weight(train, "label")
        weight_col = "class_weight"

    pipeline = build_pipeline(
        num_cols=num_cols,
        cat_cols=cat_cols,
        label_col="label",
        num_trees=args.num_trees,
        max_depth=args.max_depth,
        impurity=args.impurity,
        seed=args.seed,
        weight_col=weight_col,
    )

    model = pipeline.fit(train)
    pred = model.transform(test)

    class_names = (
        BINARY_CLASS_NAMES if args.target == "binary" else MULTICLASS_ORDER
    )
    metrics, per_class, cm_rows = evaluate_predictions(pred, class_names)
    metrics.update(
        {
            "n_train": float(train.count()),
            "n_test": float(test.count()),
            "num_trees": float(args.num_trees),
            "max_depth": float(args.max_depth),
            "weighted_model": float(1 if args.weighted else 0),
        }
    )

    print("=" * 78)
    print(f"METRIK BASELINE ({args.target})")
    for key, value in metrics.items():
        print(f"{key:24s}: {value:.4f}")

    print("Confusion matrix:")
    for row in cm_rows:
        print(
            f"  actual={row['label_name']:12s} pred={row['prediction_name']:12s} "
            f"n={row['count']}"
        )

    write_csv(metrics_to_df(spark, results_name, metrics), results_name)
    write_csv(
        spark.createDataFrame(per_class), f"{results_name}_per_class"
    )
    write_csv(
        spark.createDataFrame(cm_rows), f"{results_name}_confusion"
    )
    write_csv(
        spark.createDataFrame(importance_rows(model)), f"{results_name}_importance"
    )

    model.write().overwrite().save(f"{MODELS_DIR}/{model_name}")
    print(f"Model tersimpan di {MODELS_DIR}/{model_name}")
    spark.stop()


if __name__ == "__main__":
    main()
