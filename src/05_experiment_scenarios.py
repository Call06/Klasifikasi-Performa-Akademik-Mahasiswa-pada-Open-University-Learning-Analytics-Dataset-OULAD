"""05 - Eksperimen: ablation study, temporal cutoff, dan skalabilitas data."""

import argparse
import time

from pyspark.sql import functions as F

from oulad_common import (
    ASSESS_NUM,
    BINARY_CLASS_NAMES,
    DEMO_CAT,
    DEMO_NUM,
    KEYS,
    MULTICLASS_ORDER,
    PROCESSED_DIR,
    VLE_NUM,
    add_label,
    build_features,
    build_pipeline,
    evaluate_predictions,
    get_spark,
    importance_rows,
    read_parquet,
    read_raw,
    split_train_test,
    write_csv,
)


def train_and_eval(
    df,
    cat_cols,
    num_cols,
    target="binary",
    num_trees=100,
    max_depth=10,
    seed=42,
):
    data = add_label(df, target)
    train, test = split_train_test(data, 0.2, seed)
    pipeline = build_pipeline(
        num_cols=num_cols,
        cat_cols=cat_cols,
        label_col="label",
        num_trees=num_trees,
        max_depth=max_depth,
        seed=seed,
    )
    model = pipeline.fit(train)
    pred = model.transform(test)
    names = BINARY_CLASS_NAMES if target == "binary" else MULTICLASS_ORDER
    metrics, per_class, cm_rows = evaluate_predictions(pred, names)
    return metrics, per_class, cm_rows, model


def metric_row(scenario: str, metrics: dict) -> dict:
    row = {"scenario": scenario}
    row.update({k: round(float(v), 4) for k, v in metrics.items()})
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip_scalability", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    spark = get_spark("05_experiment_scenarios")
    full = read_parquet(spark, "oulad_features_full").cache()
    full.count()

    # ---------- 1. Ablation study ----------
    scenario_features = {
        "S1_Demografis": (
            [c for c in DEMO_CAT if c in full.columns],
            [c for c in DEMO_NUM if c in full.columns],
        ),
        "S2_Demografis_Asesmen": (
            [c for c in DEMO_CAT if c in full.columns],
            [
                c
                for c in DEMO_NUM + ASSESS_NUM
                if c in full.columns
            ],
        ),
        "S3_Lengkap_VLE": (
            [c for c in DEMO_CAT if c in full.columns],
            [
                c
                for c in DEMO_NUM + ASSESS_NUM + VLE_NUM
                if c in full.columns
            ],
        ),
    }

    ablation_rows = []
    for name, (cat_cols, num_cols) in scenario_features.items():
        metrics, per_class, cm_rows, model = train_and_eval(
            full, cat_cols, num_cols, seed=args.seed
        )
        ablation_rows.append(metric_row(name, metrics))
        print(f"Ablation {name}: accuracy={metrics['accuracy']:.4f} f1={metrics['weighted_f1']:.4f}")
        if name == "S3_Lengkap_VLE":
            write_csv(
                spark.createDataFrame(importance_rows(model)),
                "05_ablation_importance_S3",
            )

    ablation_df = spark.createDataFrame(ablation_rows).orderBy("scenario")
    write_csv(ablation_df, "05_ablation")
    print("=" * 78)
    print("ABLATION STUDY")
    ablation_df.show(truncate=False)

    # ---------- 2. Temporal cutoff ----------
    cutoff_rows = []
    cutoff_sources = [
        ("Hari_60", "oulad_features_d60"),
        ("Hari_120", "oulad_features_d120"),
        ("Full_Course", "oulad_features_full"),
    ]
    cat_s3, num_s3 = scenario_features["S3_Lengkap_VLE"]
    for name, path in cutoff_sources:
        df = read_parquet(spark, path)
        metrics, _, _, _ = train_and_eval(
            df, cat_s3, num_s3, seed=args.seed
        )
        cutoff_rows.append(metric_row(name, metrics))
        print(f"Cutoff {name}: accuracy={metrics['accuracy']:.4f} f1={metrics['weighted_f1']:.4f}")

    cutoff_df = spark.createDataFrame(cutoff_rows).orderBy("scenario")
    write_csv(cutoff_df, "05_cutoff")
    print("=" * 78)
    print("TEMPORAL CUTOFF")
    cutoff_df.show(truncate=False)

    # ---------- 3. Skalabilitas ----------
    if not args.skip_scalability:
        scale_rows = []
        total_logs = 10655280
        for fraction in [0.25, 0.50, 1.00]:
            pct = int(fraction * 100)
            t0 = time.perf_counter()
            sampled = build_features(
                spark, cutoff_day=None, sample_fraction=fraction
            ).cache()
            n_enroll = sampled.count()
            etl_seconds = time.perf_counter() - t0

            t1 = time.perf_counter()
            metrics, _, _, _ = train_and_eval(
                sampled,
                cat_s3,
                num_s3,
                num_trees=100,
                max_depth=10,
                seed=args.seed,
            )
            train_seconds = time.perf_counter() - t1
            total_seconds = etl_seconds + train_seconds

            if fraction >= 1.0:
                vle_rows = total_logs
            else:
                keys = sampled.select(*KEYS)
                vle_rows = (
                    read_raw(spark, "studentVle")
                    .join(F.broadcast(keys), KEYS, "left_semi")
                    .count()
                )

            scale_rows.append(
                {
                    "fraction": fraction,
                    "vle_rows": int(vle_rows),
                    "enrollments": int(n_enroll),
                    "etl_seconds": round(etl_seconds, 2),
                    "train_seconds": round(train_seconds, 2),
                    "total_seconds": round(total_seconds, 2),
                    "accuracy": round(float(metrics["accuracy"]), 4),
                    "weighted_f1": round(float(metrics["weighted_f1"]), 4),
                }
            )
            print(
                f"Skala {pct}%: logs={vle_rows:,} enroll={n_enroll:,} "
                f"ETL={etl_seconds:.2f}s train={train_seconds:.2f}s"
            )

            sampled.write.mode("overwrite").parquet(
                f"{PROCESSED_DIR}/scalability_{pct}"
            )
            sampled.unpersist()

        scale_df = spark.createDataFrame(scale_rows).orderBy("fraction")
        write_csv(scale_df, "05_scalability")
        print("=" * 78)
        print("SKALABILITAS")
        scale_df.show(truncate=False)
    else:
        print("Skalabilitas dilewati.")

    full.unpersist()
    spark.stop()


if __name__ == "__main__":
    main()
