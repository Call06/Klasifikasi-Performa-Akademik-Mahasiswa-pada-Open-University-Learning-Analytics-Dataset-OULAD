"""E11 - Verifikasi artefak klasifikasi dini di direktori outputs/early."""

import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EARLY_DIR = os.path.join(ROOT, "outputs", "early")
VIS_DIR = os.path.join(ROOT, "outputs", "visualizations", "early")

JSON_FILES = [
    "01_exploration.json",
    "02_understanding.json",
    "02b_summary.json",
    "03_dataset_manifest.json",
    "05_baseline.json",
    "05_cutoff_comparison.json",
    "06_weight_choice.json",
    "07_final_model.json",
    "08_scalability.json",
    "evaluation_summary.json",
    "predictions.json",
]
CSV_FILES = [
    "01_table_summary.csv",
    "02_cutoff_signal.csv",
    "02b_data_quality.csv",
    "02b_correlation.csv",
    "03_dataset_summary.csv",
    "04_q1_label_distribution.csv",
    "04_q2_module_profile.csv",
    "04_q3_at_risk_students.csv",
    "05_baseline_metrics.csv",
    "05_cutoff_comparison.csv",
    "06_class_weight_comparison.csv",
    "07_threshold_sweep.csv",
    "07_test_metrics.csv",
    "07_confusion_tuned.csv",
    "07_final_importance.csv",
    "08_scalability.csv",
    "09_module_error.csv",
    "predictions.csv",
]
PNGS = [
    "01_cutoff_tradeoff.png",
    "02_class_weight.png",
    "03_threshold_sweep.png",
    "04_confusion_matrix.png",
    "05_feature_importance.png",
    "06_scalability.png",
    "07_label_by_cutoff.png",
    "08_module_risk.png",
    "09_correlation_heatmap.png",
]


def check(path: str, parse_json: bool = False) -> tuple[bool, str]:
    if not os.path.exists(path):
        return False, "tidak ada"
    size = os.path.getsize(path)
    if size == 0:
        return False, "kosong"
    if parse_json:
        try:
            with open(path, encoding="utf-8") as handle:
                json.load(handle)
        except json.JSONDecodeError as exc:
            return False, f"JSON rusak: {exc}"
    return True, f"{size:,} byte"


def main() -> None:
    missing = []
    for name in JSON_FILES:
        ok, detail = check(os.path.join(EARLY_DIR, name), parse_json=True)
        print(f"{'OK ' if ok else 'GAGAL'} {name:32s} {detail}")
        if not ok:
            missing.append(name)
    for name in CSV_FILES:
        ok, detail = check(os.path.join(EARLY_DIR, name))
        print(f"{'OK ' if ok else 'GAGAL'} {name:32s} {detail}")
        if not ok:
            missing.append(name)
    for name in PNGS:
        ok, detail = check(os.path.join(VIS_DIR, name))
        print(f"{'OK ' if ok else 'GAGAL'} visualizations/early/{name:24s} {detail}")
        if not ok:
            missing.append(name)

    if missing:
        raise SystemExit(f"Verifikasi gagal: {len(missing)} artefak belum tersedia")
    print(f"Verifikasi berhasil: {len(JSON_FILES) + len(CSV_FILES) + len(PNGS)} artefak")


if __name__ == "__main__":
    main()
