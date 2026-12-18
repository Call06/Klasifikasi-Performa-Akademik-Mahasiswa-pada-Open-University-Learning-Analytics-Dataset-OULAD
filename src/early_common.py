"""Fungsi bersama untuk pipeline klasifikasi dini OULAD di Spark."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path

from pyspark.ml.evaluation import (
    BinaryClassificationEvaluator,
    MulticlassClassificationEvaluator,
)
from pyspark.sql import DataFrame, functions as F
from pyspark.sql.types import DoubleType

from oulad_common import (
    ASSESS_NUM,
    DEMO_CAT,
    DEMO_NUM,
    VLE_NUM,
    add_class_weight,
    build_pipeline,
)

SEED = 42
TRAIN_PERCENT = 64
VAL_PERCENT = 80
CLASS_NAMES = ["Success", "At-Risk"]
DATASETS = {
    "d30": "oulad_features_d30",
    "d60": "oulad_features_d60",
    "d120": "oulad_features_d120",
    "full": "oulad_features_full",
}
CUTOFF_DAYS = {"d30": 30, "d60": 60, "d120": 120, "full": None}
THRESHOLDS = [round(0.10 + 0.05 * i, 2) for i in range(17)]


def local_outputs() -> Path:
    override = os.environ.get("OULAD_OUTPUTS")
    if override:
        return Path(override)
    container = Path("/app/outputs")
    if container.exists():
        return container
    return Path(__file__).resolve().parents[1] / "outputs"


def save_json(relative_path: str, payload: dict) -> Path:
    path = local_outputs() / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
    return path


def load_json(relative_path: str) -> dict | None:
    path = local_outputs() / relative_path
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def save_rows_csv(relative_path: str, rows: list[dict]) -> Path:
    path = local_outputs() / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames or ["empty"])
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return path


def load_rows_csv(relative_path: str) -> list[dict]:
    path = local_outputs() / relative_path
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def split_three_way(df: DataFrame, seed: int = SEED):
    marked = df.withColumn("_bucket", F.pmod(F.hash(F.col("id_student"), F.lit(seed)), 1000))
    train = marked.filter(F.col("_bucket") < TRAIN_PERCENT * 10).drop("_bucket")
    val = marked.filter(
        (F.col("_bucket") >= TRAIN_PERCENT * 10)
        & (F.col("_bucket") < VAL_PERCENT * 10)
    ).drop("_bucket")
    test = marked.filter(F.col("_bucket") >= VAL_PERCENT * 10).drop("_bucket")
    return train, val, test


def fingerprint(df: DataFrame) -> dict:
    row = df.agg(
        F.count(F.lit(1)).alias("rows"),
        F.sum(
            F.hash(
                F.col("code_module"),
                F.col("code_presentation"),
                F.col("id_student"),
            )
        ).alias("checksum"),
    ).first()
    return {"rows": int(row["rows"]), "checksum": int(row["checksum"])}


def print_fingerprint(label: str, value: dict) -> None:
    print(f"{label} | rows={value['rows']:,} | checksum={value['checksum']}")


def feature_columns(df: DataFrame) -> tuple[list[str], list[str]]:
    num = [c for c in DEMO_NUM + ASSESS_NUM + VLE_NUM if c in df.columns]
    cat = [c for c in DEMO_CAT if c in df.columns]
    return num, cat


def add_probability(df: DataFrame) -> DataFrame:
    to_probability = F.udf(
        lambda vector: float(vector[1]) if vector is not None else 0.0,
        DoubleType(),
    )
    return df.withColumn("at_risk_probability", to_probability(F.col("probability")))


def apply_threshold(df: DataFrame, threshold: float) -> DataFrame:
    return df.withColumn(
        "threshold_prediction",
        F.when(
            F.col("at_risk_probability") >= F.lit(threshold), F.lit(1.0)
        ).otherwise(F.lit(0.0)),
    )


def binary_metrics(
    df: DataFrame, prediction_col: str = "prediction", with_auc: bool = True
) -> dict:
    row = df.agg(
        F.sum(
            F.when(
                (F.col("label") == 1) & (F.col(prediction_col) == 1), F.lit(1)
            ).otherwise(F.lit(0))
        ).alias("tp"),
        F.sum(
            F.when(
                (F.col("label") == 0) & (F.col(prediction_col) == 1), F.lit(1)
            ).otherwise(F.lit(0))
        ).alias("fp"),
        F.sum(
            F.when(
                (F.col("label") == 1) & (F.col(prediction_col) == 0), F.lit(1)
            ).otherwise(F.lit(0))
        ).alias("fn"),
        F.sum(
            F.when(
                (F.col("label") == 0) & (F.col(prediction_col) == 0), F.lit(1)
            ).otherwise(F.lit(0))
        ).alias("tn"),
    ).first()
    tp, fp, fn, tn = (int(row[name] or 0) for name in ("tp", "fp", "fn", "tn"))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    total = tp + fp + fn + tn

    evaluator = MulticlassClassificationEvaluator(
        labelCol="label", predictionCol=prediction_col
    )
    metrics = {
        "accuracy": (tp + tn) / total if total else 0.0,
        "at_risk_precision": precision,
        "at_risk_recall": recall,
        "at_risk_f1": 2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0,
        "weighted_precision": evaluator.setMetricName("weightedPrecision").evaluate(df),
        "weighted_recall": evaluator.setMetricName("weightedRecall").evaluate(df),
        "weighted_f1": evaluator.setMetricName("f1").evaluate(df),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "n": total,
    }
    if with_auc:
        metrics["auc"] = BinaryClassificationEvaluator(
            labelCol="label",
            rawPredictionCol="rawPrediction",
            metricName="areaUnderROC",
        ).evaluate(df)
    return metrics


def evaluate_threshold(df: DataFrame, threshold: float) -> dict:
    metrics = binary_metrics(
        apply_threshold(df, threshold), "threshold_prediction", with_auc=False
    )
    return {"threshold": round(float(threshold), 2), **metrics}


def choose_threshold(df: DataFrame, min_recall: float = 0.0):
    rows = [evaluate_threshold(df, threshold) for threshold in THRESHOLDS]
    eligible = [row for row in rows if row["at_risk_recall"] >= min_recall]
    best = max(
        eligible or rows,
        key=lambda row: (
            row["at_risk_f1"],
            row["at_risk_recall"],
            row["threshold"],
        ),
    )
    return best, rows


def train_model(
    train: DataFrame,
    num_cols: list[str],
    cat_cols: list[str],
    *,
    weighted: bool = False,
    seed: int = SEED,
    num_trees: int = 100,
    max_depth: int = 10,
    impurity: str = "gini",
):
    fitted_train = add_class_weight(train, "label") if weighted else train
    pipeline = build_pipeline(
        num_cols=num_cols,
        cat_cols=cat_cols,
        label_col="label",
        num_trees=num_trees,
        max_depth=max_depth,
        impurity=impurity,
        seed=seed,
        weight_col="class_weight" if weighted else None,
    )
    return pipeline.fit(fitted_train)
