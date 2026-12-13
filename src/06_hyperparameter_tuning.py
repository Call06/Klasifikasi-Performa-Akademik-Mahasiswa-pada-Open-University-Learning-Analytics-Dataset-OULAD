"""06 - Penanganan class imbalance (weightCol) dan hyperparameter tuning."""

import argparse

from pyspark.ml.classification import RandomForestClassificationModel
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.ml.tuning import ParamGridBuilder, TrainValidationSplit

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


def report_and_save(spark, model, train, test, class_names, target, params, weighted):
    pred = model.transform(test)
    metrics, per_class, cm_rows = evaluate_predictions(pred, class_names)
    metrics.update(
        {
            "n_train": float(train.count()),
            "n_test": float(test.count()),
            "num_trees": float(params["numTrees"]),
            "max_depth": float(params["maxDepth"]),
            "weighted_model": float(1 if weighted else 0),
        }
    )
    print("=" * 78)
    print(f"METRIK MODEL TUNED ({target})")
    for key, value in metrics.items():
        print(f"{key:24s}: {value:.4f}")

    write_csv(metrics_to_df(spark, f"06_tuned_{target}", metrics), f"06_tuned_{target}")
    write_csv(
        spark.createDataFrame(per_class),
        f"06_tuned_{target}_per_class",
    )
    write_csv(
        spark.createDataFrame(cm_rows),
        f"06_tuned_{target}_confusion",
    )
    write_csv(
        spark.createDataFrame(importance_rows(model)),
        f"06_tuned_{target}_importance",
    )
    write_csv(
        spark.createDataFrame([params]),
        f"06_tuned_{target}_best_params",
    )

    model_name = f"rf_tuned_{target}"
    model.write().overwrite().save(f"{MODELS_DIR}/{model_name}")
    print(f"Model tersimpan di {MODELS_DIR}/{model_name}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="oulad_features_full")
    parser.add_argument("--target", choices=["binary", "multiclass"], default="multiclass")
    parser.add_argument(
        "--mode", choices=["compare", "tune", "final", "both"], default="both"
    )
    parser.add_argument("--num_trees", type=int, default=100)
    parser.add_argument("--max_depth", type=int, default=10)
    parser.add_argument("--impurity", type=str, default="gini")
    parser.add_argument("--no_weight", action="store_true")
    parser.add_argument("--test_fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    spark = get_spark(f"06_tuning_{args.target}")
    df = add_label(read_parquet(spark, args.data), args.target)
    cat_cols = [c for c in DEMO_CAT if c in df.columns]
    num_cols = [
        c for c in DEMO_NUM + ASSESS_NUM + VLE_NUM if c in df.columns
    ]
    class_names = (
        BINARY_CLASS_NAMES if args.target == "binary" else MULTICLASS_ORDER
    )

    train, test = split_train_test(df, args.test_fraction, args.seed)
    print(f"Train={train.count():,} | Test={test.count():,}")

    compare_rows = []
    if args.mode in ("compare", "both"):
        for weighted in [False, True]:
            tr = add_class_weight(train, "label") if weighted else train
            pipeline = build_pipeline(
                num_cols=num_cols,
                cat_cols=cat_cols,
                label_col="label",
                num_trees=100,
                max_depth=10,
                seed=args.seed,
                weight_col="class_weight" if weighted else None,
            )
            model = pipeline.fit(tr)
            pred = model.transform(test)
            metrics, per_class, cm_rows = evaluate_predictions(pred, class_names)
            row = {
                "model": "weighted" if weighted else "unweighted",
                "accuracy": round(metrics["accuracy"], 4),
                "weighted_precision": round(metrics["weighted_precision"], 4),
                "weighted_recall": round(metrics["weighted_recall"], 4),
                "weighted_f1": round(metrics["weighted_f1"], 4),
                "macro_precision": round(metrics["macro_precision"], 4),
                "macro_recall": round(metrics["macro_recall"], 4),
                "macro_f1": round(metrics["macro_f1"], 4),
            }
            compare_rows.append(row)
            print(f"Compare {row['model']}: {row}")
            write_csv(
                spark.createDataFrame(cm_rows),
                f"06_compare_{args.target}_{row['model']}_confusion",
            )
            write_csv(
                spark.createDataFrame(per_class),
                f"06_compare_{args.target}_{row['model']}_per_class",
            )

        compare_df = spark.createDataFrame(compare_rows).orderBy("model")
        write_csv(compare_df, f"06_compare_{args.target}")
        print("=" * 78)
        print("PERBANDINGAN TANPA vs DENGAN weightCol")
        compare_df.show(truncate=False)

    if args.mode in ("tune", "both"):
        weighted_train = add_class_weight(train, "label")
        base_pipeline = build_pipeline(
            num_cols=num_cols,
            cat_cols=cat_cols,
            label_col="label",
            num_trees=100,
            max_depth=10,
            seed=args.seed,
            weight_col="class_weight",
        )
        rf = base_pipeline.getStages()[-1]
        grid = (
            ParamGridBuilder()
            .addGrid(rf.numTrees, [50, 100])
            .addGrid(rf.maxDepth, [5, 10, 15])
            .addGrid(rf.impurity, ["gini", "entropy"])
            .build()
        )
        evaluator = MulticlassClassificationEvaluator(
            labelCol="label", predictionCol="prediction", metricName="f1"
        )
        tvs = TrainValidationSplit(
            estimator=base_pipeline,
            estimatorParamMaps=grid,
            evaluator=evaluator,
            trainRatio=0.8,
            seed=args.seed,
            parallelism=1,
        )
        print(f"Menjalankan TrainValidationSplit dengan {len(grid)} kombinasi...")
        tvs_model = tvs.fit(weighted_train)

        grid_rows = []
        for params, score in zip(
            tvs_model.getEstimatorParamMaps(), tvs_model.validationMetrics
        ):
            grid_rows.append(
                {
                    "numTrees": int(params[rf.numTrees]),
                    "maxDepth": int(params[rf.maxDepth]),
                    "impurity": str(params[rf.impurity]),
                    "f1_validation": round(float(score), 4),
                }
            )
        grid_df = spark.createDataFrame(grid_rows).orderBy(
            "f1_validation", ascending=False
        )
        write_csv(grid_df, f"06_tuning_grid_{args.target}")
        print("Grid tuning (top 5):")
        grid_df.show(5, truncate=False)

        best = tvs_model.bestModel
        best_rf = next(
            s for s in best.stages if isinstance(s, RandomForestClassificationModel)
        )
        best_params = {
            "numTrees": int(best_rf.getNumTrees),
            "maxDepth": int(best_rf.getMaxDepth()),
            "impurity": str(best_rf.getImpurity()),
        }
        print(f"Parameter terbaik: {best_params}")
        report_and_save(
            spark, best, train, test, class_names, args.target, best_params, True
        )

    if args.mode == "final":
        weighted = not args.no_weight
        tr = add_class_weight(train, "label") if weighted else train
        pipeline = build_pipeline(
            num_cols=num_cols,
            cat_cols=cat_cols,
            label_col="label",
            num_trees=args.num_trees,
            max_depth=args.max_depth,
            impurity=args.impurity,
            seed=args.seed,
            weight_col="class_weight" if weighted else None,
        )
        params = {
            "numTrees": args.num_trees,
            "maxDepth": args.max_depth,
            "impurity": args.impurity,
        }
        print(f"Melatih ulang model final pada seluruh data latih: {params}")
        report_and_save(
            spark,
            pipeline.fit(tr),
            train,
            test,
            class_names,
            args.target,
            params,
            weighted,
        )

    spark.stop()


if __name__ == "__main__":
    main()
