"""Smoke test cepat: pastikan pipeline MLlib bisa fit untuk semua konfigurasi."""

from pyspark.sql import functions as F

from oulad_common import (
    ASSESS_NUM,
    BINARY_CLASS_NAMES,
    DEMO_CAT,
    DEMO_NUM,
    MULTICLASS_ORDER,
    VLE_NUM,
    add_class_weight,
    add_label,
    build_pipeline,
    evaluate_predictions,
    get_spark,
    importance_rows,
    read_parquet,
    split_train_test,
)


def run(df, target: str, weighted: bool) -> None:
    names = BINARY_CLASS_NAMES if target == "binary" else MULTICLASS_ORDER
    cat_cols = [c for c in DEMO_CAT if c in df.columns]
    num_cols = [c for c in DEMO_NUM + ASSESS_NUM + VLE_NUM if c in df.columns]
    train, test = split_train_test(df, 0.2, 42)
    if weighted:
        train = add_class_weight(train, "label")
    pipeline = build_pipeline(
        num_cols=num_cols,
        cat_cols=cat_cols,
        num_trees=10,
        max_depth=4,
        weight_col="class_weight" if weighted else None,
    )
    model = pipeline.fit(train)
    metrics, _, _ = evaluate_predictions(
        model.transform(test).fillna(0, subset=["label"]), names
    )
    top = importance_rows(model)[:3]
    print(
        f"OK target={target} weighted={weighted} "
        f"accuracy={metrics['accuracy']:.3f} top={[r['feature'] for r in top]}"
    )


def main() -> None:
    spark = get_spark("smoke_test_pipeline")
    base = read_parquet(spark, "oulad_features_full").limit(4000).cache()
    for target in ["binary", "multiclass"]:
        data = add_label(base, target).filter(F.col("label") >= 0)
        for weighted in [False, True]:
            run(data, target, weighted)
    spark.stop()
    print("SMOKE TEST LULUS")


if __name__ == "__main__":
    main()
