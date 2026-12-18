"""Step 2b - EDA lokal dengan Pandas untuk kualitas data dan korelasi dini."""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
OUT = os.path.join(ROOT, "outputs", "early")
VIS = os.path.join(ROOT, "outputs", "visualizations", "early")
KEYS = ["code_module", "code_presentation", "id_student"]

sns.set_theme(style="whitegrid", context="paper")
plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 300, "savefig.bbox": "tight"})


def quality_row(name: str, df: pd.DataFrame, key_cols: list[str]) -> dict:
    return {
        "dataset": name,
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "missing_cells": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_keys": int(df.duplicated(subset=key_cols).sum()) if key_cols else 0,
    }


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(VIS, exist_ok=True)

    info = pd.read_csv(os.path.join(RAW, "studentInfo.csv"), na_values="?")
    reg = pd.read_csv(os.path.join(RAW, "studentRegistration.csv"), na_values="?")
    courses = pd.read_csv(os.path.join(RAW, "courses.csv"), na_values="?")
    assessments = pd.read_csv(os.path.join(RAW, "assessments.csv"), na_values="?")
    sa = pd.read_csv(os.path.join(RAW, "studentAssessment.csv"), na_values="?")
    vle = pd.read_csv(os.path.join(RAW, "studentVle.csv"), na_values="?", nrows=1_000_000)

    quality = [
        quality_row("studentInfo", info, KEYS),
        quality_row("studentRegistration", reg, KEYS),
        quality_row("courses", courses, ["code_module", "code_presentation"]),
        quality_row("assessments", assessments, ["id_assessment"]),
        quality_row("studentAssessment", sa, ["id_assessment", "id_student"]),
        quality_row("studentVle (1 juta baris pertama)", vle, ["id_site", "id_student", "date"]),
    ]
    pd.DataFrame(quality).to_csv(os.path.join(OUT, "02b_data_quality.csv"), index=False)

    base = info.merge(
        reg[KEYS + ["date_registration"]], on=KEYS, how="left"
    ).merge(
        courses[["code_module", "code_presentation", "module_presentation_length"]],
        on=["code_module", "code_presentation"], how="left",
    )
    base["label_at_risk"] = base["final_result"].isin(["Fail", "Withdrawn"]).astype(int)
    base["registration_days_before_start"] = -base["date_registration"]

    core = assessments[assessments["assessment_type"] != "Exam"][
        ["id_assessment", "code_module", "code_presentation", "date", "weight"]
    ]
    scored = sa.merge(core, on="id_assessment", how="inner")
    scored = scored[scored["date_submitted"] <= 60]
    assess = scored.groupby(KEYS).agg(
        assessments_submitted=("id_assessment", "nunique"),
        avg_assessment_score=("score", "mean"),
        failed_assessment_count=("score", lambda s: int((s < 40).sum())),
        late_submission_count=("date", lambda s: 0),
    ).reset_index()
    late = scored[scored["date"].notna() & (scored["date_submitted"] > scored["date"])]
    late_count = late.groupby(KEYS).size().rename("late_submission_count").reset_index()
    assess = assess.drop(columns="late_submission_count").merge(late_count, on=KEYS, how="left")
    assess["late_submission_count"] = assess["late_submission_count"].fillna(0)
    assess["assessment_completion"] = assess["assessments_submitted"]

    early_vle = vle[vle["date"] <= 60]
    vle_agg = early_vle.groupby(KEYS).agg(
        total_clicks=("sum_click", "sum"),
        active_days=("date", "nunique"),
        unique_sites=("id_site", "nunique"),
        last_activity_day=("date", "max"),
    ).reset_index()

    model_df = base.merge(assess, on=KEYS, how="left").merge(vle_agg, on=KEYS, how="left")
    num_cols = [
        "num_of_prev_attempts", "studied_credits", "registration_days_before_start",
        "module_presentation_length", "assessments_submitted", "avg_assessment_score",
        "failed_assessment_count", "late_submission_count", "total_clicks",
        "active_days", "unique_sites", "last_activity_day", "label_at_risk",
    ]
    for col in num_cols:
        model_df[col] = pd.to_numeric(model_df[col], errors="coerce").fillna(0)

    corr = model_df[num_cols].corr(numeric_only=True)
    target_corr = corr["label_at_risk"].drop("label_at_risk").sort_values(key=abs, ascending=False)
    corr_out = pd.DataFrame({
        "feature": target_corr.index,
        "correlation_with_at_risk": target_corr.values.round(6),
    })
    corr_out.to_csv(os.path.join(OUT, "02b_correlation.csv"), index=False)

    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr, cmap="RdBu_r", center=0, ax=ax, cbar_kws={"label": "Pearson r"})
    ax.set_title("Korelasi Pearson fitur dini (sampel VLE 1 juta baris)")
    fig.savefig(os.path.join(VIS, "09_correlation_heatmap.png"))
    plt.close(fig)

    payload = {
        "sample_vle_rows": int(len(vle)),
        "model_rows": int(len(model_df)),
        "at_risk_pct": round(float(model_df["label_at_risk"].mean() * 100), 4),
        "top_correlations": corr_out.head(10).to_dict("records"),
    }
    with open(os.path.join(OUT, "02b_summary.json"), "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)

    print(f"EDA lokal: {len(model_df):,} enrollment | korelasi teratas: {payload['top_correlations'][:3]}")


if __name__ == "__main__":
    main()
