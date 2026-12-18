"""E03 - Bangun dataset klasifikasi dini per cutoff dan audit kebocoran."""

import argparse

from pyspark.sql import functions as F

from early_common import (
    CUTOFF_DAYS,
    DATASETS,
    fingerprint,
    print_fingerprint,
    save_json,
    save_rows_csv,
    split_three_way,
)
from oulad_common import ALL_FEATURES, build_features, get_spark, save_features

FORBIDDEN = {"exam_score", "exam_entries", "date_unregistration"}
REQUIRED = {"label_at_risk", "final_result", "id_student", "code_module"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cutoffs", nargs="+", default=["d30", "d60", "d120"])
    parser.add_argument("--include_full", action="store_true")
    args = parser.parse_args()

    cutoffs = list(args.cutoffs)
    if args.include_full:
        cutoffs.append("full")
    spark = get_spark("E03_prepare")
    manifest = {"seed": 42, "split": "64:16:20 by hash(id_student)", "datasets": {}}
    rows = []

    for key in cutoffs:
        if key not in CUTOFF_DAYS:
            raise ValueError(f"cutoff tidak dikenal: {key}")
        name = DATASETS[key]
        df = build_features(spark, cutoff_day=CUTOFF_DAYS[key]).cache()
        n = df.count()

        leaked = FORBIDDEN.intersection(df.columns)
        missing = REQUIRED.difference(df.columns)
        if leaked or missing:
            raise RuntimeError(f"{key}: leaked={leaked}, missing={missing}")

        train, val, test = split_three_way(df)
        train_fp = fingerprint(train)
        val_fp = fingerprint(val)
        test_fp = fingerprint(test)
        label_counts = {
            str(int(r["label_at_risk"])): int(r["count"])
            for r in df.groupBy("label_at_risk").count().collect()
        }
        entry = {
            "dataset": name,
            "cutoff_day": CUTOFF_DAYS[key],
            "rows": n,
            "columns": len(df.columns),
            "label_counts": label_counts,
            "fingerprints": {
                "train": train_fp,
                "val": val_fp,
                "test": test_fp,
            },
            "leakage_check": "lolos",
        }
        manifest["datasets"][key] = entry
        rows.append(
            {
                "dataset": name,
                "cutoff_day": CUTOFF_DAYS[key] if CUTOFF_DAYS[key] else "full",
                "rows": n,
                "columns": len(df.columns),
                "label_success": label_counts.get("0", 0),
                "label_at_risk": label_counts.get("1", 0),
                "train_rows": train_fp["rows"],
                "val_rows": val_fp["rows"],
                "test_rows": test_fp["rows"],
            }
        )

        print("=" * 78)
        print(f"{name}: {n:,} baris x {len(df.columns)} kolom | {label_counts}")
        print_fingerprint("train", train_fp)
        print_fingerprint("val  ", val_fp)
        print_fingerprint("test ", test_fp)

        save_features(df, name)
        feature_cols = [c for c in ALL_FEATURES if c in df.columns]
        print(f"Fitur model: {len(feature_cols)} kolom")
        df.unpersist()

    save_json("early/03_dataset_manifest.json", manifest)
    path = save_rows_csv("early/03_dataset_summary.csv", rows)
    print(f"Manifest tersimpan: {path}")
    spark.stop()


if __name__ == "__main__":
    main()
