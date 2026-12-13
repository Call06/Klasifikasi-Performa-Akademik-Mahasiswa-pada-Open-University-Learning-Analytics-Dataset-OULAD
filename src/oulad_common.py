"""Utilitas bersama untuk pipeline OULAD (HDFS + Spark SQL + Spark MLlib)."""

from __future__ import annotations

import time

from pyspark.ml import Pipeline
from pyspark.ml.classification import RandomForestClassificationModel, RandomForestClassifier
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.ml.feature import Imputer, StringIndexer, VectorAssembler
from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql.types import (
    DoubleType,
    IntegerType,
    LongType,
    StringType,
    StructField,
    StructType,
)

HDFS_BASE = "hdfs://namenode:9000/oulad"
RAW_DIR = f"{HDFS_BASE}/raw"
PROCESSED_DIR = f"{HDFS_BASE}/processed"
RESULTS_DIR = f"{HDFS_BASE}/results"
MODELS_DIR = f"{HDFS_BASE}/models"

KEYS = ["code_module", "code_presentation", "id_student"]

SCHEMAS = {
    "courses": StructType(
        [
            StructField("code_module", StringType(), True),
            StructField("code_presentation", StringType(), True),
            StructField("module_presentation_length", IntegerType(), True),
        ]
    ),
    "assessments": StructType(
        [
            StructField("code_module", StringType(), True),
            StructField("code_presentation", StringType(), True),
            StructField("id_assessment", IntegerType(), True),
            StructField("assessment_type", StringType(), True),
            StructField("date", IntegerType(), True),
            StructField("weight", DoubleType(), True),
        ]
    ),
    "vle": StructType(
        [
            StructField("id_site", IntegerType(), True),
            StructField("code_module", StringType(), True),
            StructField("code_presentation", StringType(), True),
            StructField("activity_type", StringType(), True),
            StructField("week_from", IntegerType(), True),
            StructField("week_to", IntegerType(), True),
        ]
    ),
    "studentInfo": StructType(
        [
            StructField("code_module", StringType(), True),
            StructField("code_presentation", StringType(), True),
            StructField("id_student", LongType(), True),
            StructField("gender", StringType(), True),
            StructField("region", StringType(), True),
            StructField("highest_education", StringType(), True),
            StructField("imd_band", StringType(), True),
            StructField("age_band", StringType(), True),
            StructField("num_of_prev_attempts", IntegerType(), True),
            StructField("studied_credits", IntegerType(), True),
            StructField("disability", StringType(), True),
            StructField("final_result", StringType(), True),
        ]
    ),
    "studentRegistration": StructType(
        [
            StructField("code_module", StringType(), True),
            StructField("code_presentation", StringType(), True),
            StructField("id_student", LongType(), True),
            StructField("date_registration", IntegerType(), True),
            StructField("date_unregistration", IntegerType(), True),
        ]
    ),
    "studentAssessment": StructType(
        [
            StructField("id_assessment", IntegerType(), True),
            StructField("id_student", LongType(), True),
            StructField("date_submitted", IntegerType(), True),
            StructField("is_banked", IntegerType(), True),
            StructField("score", IntegerType(), True),
        ]
    ),
    "studentVle": StructType(
        [
            StructField("code_module", StringType(), True),
            StructField("code_presentation", StringType(), True),
            StructField("id_student", LongType(), True),
            StructField("id_site", IntegerType(), True),
            StructField("date", IntegerType(), True),
            StructField("sum_click", IntegerType(), True),
        ]
    ),
}

ACTIVITY_TYPES = [
    "quiz",
    "oucontent",
    "forumng",
    "resource",
    "subpage",
    "url",
    "homepage",
    "questionnaire",
    "ouwiki",
    "oucollaborate",
    "externalquiz",
]

DEMO_CAT = [
    "gender",
    "region",
    "highest_education",
    "imd_band",
    "age_band",
    "disability",
    "code_module",
]

DEMO_NUM = [
    "num_of_prev_attempts",
    "studied_credits",
    "registration_days_before_start",
    "module_presentation_length",
]

ASSESS_NUM = [
    "expected_assessments",
    "assessments_submitted",
    "assessment_completion",
    "avg_tma_score",
    "avg_cma_score",
    "avg_assessment_score",
    "weighted_score",
    "assessment_pass_rate",
    "failed_assessment_count",
    "late_submission_count",
    "late_submission_ratio",
    "days_before_deadline_avg",
    "max_score",
    "min_score",
    "score_stddev",
    "banked_count",
]

VLE_NUM = [
    "total_clicks",
    "log_total_clicks",
    "active_days",
    "unique_sites",
    "max_site_day_clicks",
    "first_activity_day",
    "last_activity_day",
    "clicks_per_active_day",
    "activity_span",
    "recency_days",
    "clicks_first_30d",
    "active_days_first_30d",
] + [f"clicks_{t}" for t in ACTIVITY_TYPES]

ALL_FEATURES = DEMO_CAT + DEMO_NUM + ASSESS_NUM + VLE_NUM
BINARY_CLASS_NAMES = ["Success", "At-Risk"]
MULTICLASS_ORDER = ["Distinction", "Fail", "Pass", "Withdrawn"]


def get_spark(app_name: str) -> SparkSession:
    spark = (
        SparkSession.builder.appName(app_name)
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
        .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
        .config("spark.driver.maxResultSize", "256m")
        .config("spark.sql.files.maxPartitionBytes", "64m")
        .config("spark.sql.broadcastTimeout", "600")
        .config("spark.sql.parquet.compression.codec", "snappy")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    return spark


def read_raw(spark: SparkSession, name: str) -> DataFrame:
    return spark.read.csv(
        f"{RAW_DIR}/{name}.csv",
        header=True,
        schema=SCHEMAS[name],
        nullValue="?",
        mode="PERMISSIVE",
    )


def read_parquet(spark: SparkSession, name: str) -> DataFrame:
    return spark.read.parquet(f"{PROCESSED_DIR}/{name}")


def write_csv(df: DataFrame, name: str) -> None:
    df.coalesce(1).write.mode("overwrite").option("header", True).csv(
        f"{RESULTS_DIR}/{name}"
    )


def write_parquet(df: DataFrame, name: str) -> None:
    df.write.mode("overwrite").parquet(f"{PROCESSED_DIR}/{name}")


def _count_expr(col_name: str):
    return F.sum(F.when(F.col(f"`{col_name}`").isNull(), 1).otherwise(0)).alias(
        col_name
    )


def missing_summary(df: DataFrame, table: str) -> DataFrame:
    cols = df.columns
    row = df.agg(
        F.count(F.lit(1)).alias("__n"),
        *[_count_expr(c) for c in cols],
    ).collect()[0]
    n = int(row["__n"])
    data = [
        {
            "table": table,
            "column": c,
            "missing": int(row[c]),
            "missing_pct": round(100.0 * int(row[c]) / n, 4) if n else 0.0,
        }
        for c in cols
    ]
    return df.sparkSession.createDataFrame(data)


def table_summary(df: DataFrame, table: str) -> dict:
    return {
        "table": table,
        "rows": df.count(),
        "columns": len(df.columns),
        "column_names": ", ".join(df.columns),
    }


def build_features(
    spark: SparkSession,
    cutoff_day: int | None = None,
    sample_fraction: float = 1.0,
    include_exam: bool = False,
) -> DataFrame:
    """Bangun dataset tingkat enrollment tanpa kebocoran data pasca-cutoff."""
    cutoff = int(cutoff_day) if cutoff_day is not None else 10**6

    info = read_raw(spark, "studentInfo")
    reg = read_raw(spark, "studentRegistration")
    courses = read_raw(spark, "courses")
    assessments = read_raw(spark, "assessments")
    sa = read_raw(spark, "studentAssessment")
    vle = read_raw(spark, "vle")
    svle = read_raw(spark, "studentVle")

    base = (
        info.join(reg.select(*KEYS, "date_registration"), KEYS, "left")
        .join(courses, ["code_module", "code_presentation"], "left")
        .withColumn(
            "registration_days_before_start", -F.col("date_registration")
        )
        .withColumn(
            "label_at_risk",
            F.when(F.col("final_result").isin("Fail", "Withdrawn"), F.lit(1)).otherwise(
                F.lit(0)
            ),
        )
    )

    if sample_fraction < 1.0:
        base = base.withColumn(
            "_sample",
            F.pmod(F.hash(F.col("id_student"), F.lit(2026)), 1000),
        ).filter(F.col("_sample") < int(round(sample_fraction * 1000)))
        base = base.drop("_sample")

    base = base.cache()
    base.count()
    base_keys = base.select(*KEYS)

    # ---------- Asesmen (TMA/CMA; exam dipisah) ----------
    core = assessments.filter(F.col("assessment_type") != "Exam")
    w = Window.partitionBy("code_module", "code_presentation")
    core = (
        core.withColumn("_wsum", F.sum("weight").over(w))
        .withColumn("_wcount", F.count("*").over(w))
        .withColumn(
            "weight_norm",
            F.when(
                F.col("_wsum") > 0, F.col("weight") / F.col("_wsum")
            ).otherwise(F.lit(1.0) / F.col("_wcount")),
        )
    )

    core_sa = sa.join(
        core.select(
            "id_assessment",
            "code_module",
            "code_presentation",
            "assessment_type",
            "date",
            "weight_norm",
        ),
        "id_assessment",
        "inner",
    ).filter(F.col("date_submitted") <= cutoff)

    if sample_fraction < 1.0:
        core_sa = core_sa.join(F.broadcast(base_keys), KEYS, "left_semi")

    assess_agg = core_sa.groupBy(*KEYS).agg(
        F.countDistinct("id_assessment").alias("assessments_submitted"),
        F.avg(
            F.when(F.col("assessment_type") == "TMA", F.col("score"))
        ).alias("avg_tma_score"),
        F.avg(
            F.when(F.col("assessment_type") == "CMA", F.col("score"))
        ).alias("avg_cma_score"),
        F.avg("score").alias("avg_assessment_score"),
        F.sum(
            F.when(
                F.col("score").isNotNull(),
                F.col("score") * F.col("weight_norm"),
            )
        ).alias("_weighted_sum"),
        F.sum(
            F.when(F.col("score").isNotNull(), F.col("weight_norm"))
        ).alias("_weight_used"),
        F.avg(
            F.when(F.col("score") >= 40, F.lit(1.0)).otherwise(F.lit(0.0))
        ).alias("assessment_pass_rate"),
        F.sum(
            F.when(F.col("score") < 40, F.lit(1)).otherwise(F.lit(0))
        ).alias("failed_assessment_count"),
        F.sum(
            F.when(
                F.col("date").isNotNull()
                & (F.col("date_submitted") > F.col("date")),
                F.lit(1),
            ).otherwise(F.lit(0))
        ).alias("late_submission_count"),
        F.sum(
            F.when(F.col("date").isNotNull(), F.lit(1)).otherwise(F.lit(0))
        ).alias("_due_count"),
        F.avg(
            F.when(
                F.col("date").isNotNull(),
                F.col("date") - F.col("date_submitted"),
            )
        ).alias("days_before_deadline_avg"),
        F.max("score").alias("max_score"),
        F.min("score").alias("min_score"),
        F.stddev("score").alias("score_stddev"),
        F.sum("is_banked").alias("banked_count"),
    )
    assess_agg = (
        assess_agg.withColumn(
            "weighted_score",
            F.when(
                F.col("_weight_used") > 0,
                F.col("_weighted_sum") / F.col("_weight_used"),
            ),
        )
        .withColumn(
            "late_submission_ratio",
            F.when(
                F.col("_due_count") > 0,
                F.col("late_submission_count") / F.col("_due_count"),
            ),
        )
        .drop("_weighted_sum", "_weight_used", "_due_count")
    )

    expected = (
        core.filter(
            F.col("date").isNotNull() & (F.col("date") <= cutoff)
        )
        .groupBy("code_module", "code_presentation")
        .agg(F.count("*").alias("expected_assessments"))
    )

    base = base.join(assess_agg, KEYS, "left").join(
        expected, ["code_module", "code_presentation"], "left"
    )
    base = base.fillna(
        0,
        subset=[
            "expected_assessments",
            "assessments_submitted",
            "failed_assessment_count",
            "late_submission_count",
            "banked_count",
        ],
    )
    base = base.withColumn(
        "assessment_completion",
        F.when(
            F.col("expected_assessments") > 0,
            F.col("assessments_submitted") / F.col("expected_assessments"),
        ).otherwise(F.lit(0.0)),
    ).fillna(0.0, subset=["late_submission_ratio"])

    if include_exam:
        exam = assessments.filter(F.col("assessment_type") == "Exam").select(
            "id_assessment", "code_module", "code_presentation", "date"
        )
        exam_sa = sa.join(exam, "id_assessment", "inner").filter(
            F.col("date_submitted") <= cutoff
        )
        if sample_fraction < 1.0:
            exam_sa = exam_sa.join(F.broadcast(base_keys), KEYS, "left_semi")
        exam_agg = exam_sa.groupBy(*KEYS).agg(
            F.avg("score").alias("exam_score"),
            F.count("*").alias("exam_entries"),
        )
        base = base.join(exam_agg, KEYS, "left").fillna(
            0, subset=["exam_entries"]
        )

    # ---------- Log VLE ----------
    svle_f = svle.filter(F.col("date") <= cutoff)
    if sample_fraction < 1.0:
        svle_f = svle_f.join(F.broadcast(base_keys), KEYS, "left_semi")

    vle_meta = vle.select("id_site", "activity_type").cache()
    svle_f = svle_f.join(F.broadcast(vle_meta), "id_site", "left")

    type_exprs = [
        F.sum(
            F.when(F.col("activity_type") == t, F.col("sum_click")).otherwise(
                F.lit(0)
            )
        ).alias(f"clicks_{t}")
        for t in ACTIVITY_TYPES
    ]
    vle_agg = svle_f.groupBy(*KEYS).agg(
        F.sum("sum_click").alias("total_clicks"),
        F.countDistinct("date").alias("active_days"),
        F.countDistinct("id_site").alias("unique_sites"),
        F.max("sum_click").alias("max_site_day_clicks"),
        F.min("date").alias("first_activity_day"),
        F.max("date").alias("last_activity_day"),
        F.sum(
            F.when(F.col("date") <= 30, F.col("sum_click")).otherwise(F.lit(0))
        ).alias("clicks_first_30d"),
        F.countDistinct(
            F.when(F.col("date") <= 30, F.col("date"))
        ).alias("active_days_first_30d"),
        *type_exprs,
    )

    base = base.join(vle_agg, KEYS, "left")

    vle_count_cols = [
        "total_clicks",
        "active_days",
        "unique_sites",
        "max_site_day_clicks",
        "clicks_first_30d",
        "active_days_first_30d",
    ] + [f"clicks_{t}" for t in ACTIVITY_TYPES]
    base = base.fillna(0, subset=vle_count_cols)

    obs_end = (
        F.least(F.lit(cutoff), F.col("module_presentation_length"))
        if cutoff < 10**6
        else F.col("module_presentation_length")
    )
    base = (
        base.withColumn(
            "recency_days",
            F.when(
                F.col("last_activity_day").isNull(), obs_end
            ).otherwise(obs_end - F.col("last_activity_day")),
        )
        .withColumn(
            "activity_span",
            F.when(
                F.col("last_activity_day").isNull(), F.lit(0)
            ).otherwise(
                F.col("last_activity_day") - F.col("first_activity_day")
            ),
        )
        .withColumn(
            "clicks_per_active_day",
            F.when(
                F.col("active_days") > 0,
                F.col("total_clicks") / F.col("active_days"),
            ).otherwise(F.lit(0.0)),
        )
        .withColumn("log_total_clicks", F.log1p(F.col("total_clicks")))
    )

    feature_cols = [c for c in ALL_FEATURES if c in base.columns]
    if include_exam:
        feature_cols += ["exam_score", "exam_entries"]

    out_cols = (
        KEYS
        + ["final_result", "label_at_risk"]
        + [c for c in feature_cols if c not in KEYS]
    )
    out = base.select(*out_cols).drop("date_registration", "date_unregistration")
    out = out.fillna(0, subset=["exam_entries"]) if include_exam else out
    return out


def save_features(df: DataFrame, name: str) -> None:
    write_parquet(df, name)


def split_train_test(
    df: DataFrame, test_fraction: float = 0.2, seed: int = 42
) -> tuple[DataFrame, DataFrame]:
    """Split sadar-mahasiswa: id_student yang sama tidak muncul di dua sisi."""
    threshold = int(round(test_fraction * 1000))
    marked = df.withColumn(
        "_split", F.pmod(F.hash(F.col("id_student"), F.lit(seed)), 1000)
    )
    test = marked.filter(F.col("_split") < threshold).drop("_split")
    train = marked.filter(F.col("_split") >= threshold).drop("_split")
    return train, test


def add_label(df: DataFrame, target: str) -> DataFrame:
    if target == "binary":
        return df.withColumn("label", F.col("label_at_risk").cast("double"))
    mapping = {"Distinction": 0.0, "Fail": 1.0, "Pass": 2.0, "Withdrawn": 3.0}
    expr = None
    for name, value in mapping.items():
        cond = F.when(F.col("final_result") == name, F.lit(value))
        expr = cond if expr is None else expr.when(F.col("final_result") == name, F.lit(value))
    return df.withColumn("label", expr.otherwise(F.lit(-1.0)))


def add_class_weight(df: DataFrame, label_col: str = "label") -> DataFrame:
    counts = {int(r[label_col]): int(r["count"]) for r in df.groupBy(label_col).count().collect()}
    total = sum(counts.values())
    k = len(counts)
    expr = None
    for label_value, count in counts.items():
        cond = F.when(
            F.col(label_col) == float(label_value), F.lit(total / (k * count))
        )
        expr = cond if expr is None else expr.when(
            F.col(label_col) == float(label_value), F.lit(total / (k * count))
        )
    return df.withColumn("class_weight", expr.otherwise(F.lit(1.0)))


def build_pipeline(
    num_cols: list[str],
    cat_cols: list[str],
    label_col: str = "label",
    num_trees: int = 100,
    max_depth: int = 10,
    impurity: str = "gini",
    max_bins: int = 32,
    seed: int = 42,
    weight_col: str | None = None,
) -> Pipeline:
    indexers = [
        StringIndexer(
            inputCol=c, outputCol=f"{c}_idx", handleInvalid="keep"
        )
        for c in cat_cols
    ]
    imputer = Imputer(
        inputCols=num_cols,
        outputCols=[f"{c}_imp" for c in num_cols],
        strategy="median",
    )
    assembler = VectorAssembler(
        inputCols=[f"{c}_imp" for c in num_cols]
        + [f"{c}_idx" for c in cat_cols],
        outputCol="features",
        handleInvalid="keep",
    )
    rf_params = {
        "labelCol": label_col,
        "featuresCol": "features",
        "numTrees": num_trees,
        "maxDepth": max_depth,
        "impurity": impurity,
        "maxBins": max_bins,
        "seed": seed,
    }
    # weightCol tidak boleh dikirim sebagai null: Spark 3.5 gagal validasi skema.
    if weight_col is not None:
        rf_params["weightCol"] = weight_col
    rf = RandomForestClassifier(**rf_params)
    return Pipeline(stages=indexers + [imputer, assembler, rf])


def evaluate_predictions(
    pred: DataFrame, class_names: list[str]
) -> tuple[dict, list[dict], list[dict]]:
    evaluator = MulticlassClassificationEvaluator(
        labelCol="label", predictionCol="prediction"
    )
    metrics = {
        "accuracy": evaluator.setMetricName("accuracy").evaluate(pred),
        "weighted_precision": evaluator.setMetricName(
            "weightedPrecision"
        ).evaluate(pred),
        "weighted_recall": evaluator.setMetricName("weightedRecall").evaluate(
            pred
        ),
        "weighted_f1": evaluator.setMetricName("f1").evaluate(pred),
    }

    cm_rows = [
        {
            "label": int(r["label"]),
            "prediction": int(r["prediction"]),
            "count": int(r["count"]),
            "label_name": class_names[int(r["label"])]
            if 0 <= int(r["label"]) < len(class_names)
            else str(int(r["label"])),
            "prediction_name": class_names[int(r["prediction"])]
            if 0 <= int(r["prediction"]) < len(class_names)
            else str(int(r["prediction"])),
        }
        for r in pred.groupBy("label", "prediction")
        .count()
        .orderBy("label", "prediction")
        .collect()
    ]

    n_classes = len(class_names)
    tp = [0] * n_classes
    fp = [0] * n_classes
    fn = [0] * n_classes
    support = [0] * n_classes
    for row in cm_rows:
        lab, prd, cnt = row["label"], row["prediction"], row["count"]
        if 0 <= lab < n_classes:
            support[lab] += cnt
            if lab == prd:
                tp[lab] += cnt
            else:
                fn[lab] += cnt
        if 0 <= prd < n_classes and prd != lab:
            fp[prd] += cnt

    per_class = []
    for i, name in enumerate(class_names):
        precision = tp[i] / (tp[i] + fp[i]) if (tp[i] + fp[i]) else 0.0
        recall = tp[i] / (tp[i] + fn[i]) if (tp[i] + fn[i]) else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall)
            else 0.0
        )
        per_class.append(
            {
                "class_id": i,
                "class_name": name,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "support": support[i],
            }
        )

    metrics["macro_precision"] = sum(r["precision"] for r in per_class) / n_classes
    metrics["macro_recall"] = sum(r["recall"] for r in per_class) / n_classes
    metrics["macro_f1"] = sum(r["f1"] for r in per_class) / n_classes
    metrics["n"] = pred.count()
    return metrics, per_class, cm_rows


def metrics_to_df(spark: SparkSession, name: str, metrics: dict) -> DataFrame:
    data = [{"metric": k, "value": float(v)} for k, v in metrics.items()]
    return spark.createDataFrame(data)


def importance_rows(model, class_names: list[str] | None = None) -> list[dict]:
    assembler = next(
        s for s in model.stages if isinstance(s, VectorAssembler)
    )
    rf = next(
        s for s in model.stages if isinstance(s, RandomForestClassificationModel)
    )
    names = assembler.getInputCols()
    values = rf.featureImportances.toArray()
    if len(names) != len(values):
        raise ValueError(
            f"feature importance mismatch: {len(names)} names vs {len(values)} values"
        )
    rows = []
    for n, v in zip(names, values):
        clean = n
        for suffix in ("_imp", "_idx"):
            if clean.endswith(suffix):
                clean = clean[: -len(suffix)]
        rows.append({"feature": clean, "importance": float(v)})
    return sorted(rows, key=lambda r: r["importance"], reverse=True)


class Timer:
    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, *args):
        self.elapsed = time.perf_counter() - self.start
