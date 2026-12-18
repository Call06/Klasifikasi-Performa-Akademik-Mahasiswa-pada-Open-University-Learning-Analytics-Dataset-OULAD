"""E10 - Visualisasi lokal hasil klasifikasi dini OULAD."""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EARLY_DIR = os.path.join(ROOT, "outputs", "early")
OUT_DIR = os.path.join(ROOT, "outputs", "visualizations", "early")

CUTOFF_COLORS = {"d30": "#90CAF9", "d60": "#1565C0", "d120": "#2E7D32", "full": "#EF6C00"}

sns.set_theme(style="whitegrid", context="paper")
plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
})


def read(name: str) -> pd.DataFrame | None:
    path = os.path.join(EARLY_DIR, name)
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        print(f"  (skip) {name}")
        return None
    return pd.read_csv(path)


def save(fig, name: str) -> None:
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path)
    plt.close(fig)
    print(f"  -> {path}")


def cutoff_plot() -> None:
    df = read("05_cutoff_comparison.csv")
    if df is None:
        return
    df = df[df["cutoff_day"].isin(["30", "60", "120"])]
    fig, ax = plt.subplots(figsize=(7, 4))
    x = df["cutoff_day"].astype(int)
    ax.plot(x, df["accuracy"], marker="o", label="Accuracy")
    ax.plot(x, df["at_risk_f1"], marker="s", label="At-Risk F1")
    ax.plot(x, df["at_risk_recall"], marker="^", label="At-Risk Recall")
    ax.set_xlabel("Hari cutoff")
    ax.set_ylabel("Skor")
    ax.set_xticks([30, 60, 120])
    ax.set_ylim(0, 1)
    ax.set_title("Trade-off ketepatan vs kedinian deteksi")
    ax.legend(ncol=3, fontsize=9)
    save(fig, "01_cutoff_tradeoff.png")


def weight_plot() -> None:
    df = read("06_class_weight_comparison.csv")
    if df is None:
        return
    metrics = ["val_at_risk_f1", "test_at_risk_f1", "test_at_risk_recall"]
    x = range(len(df))
    fig, ax = plt.subplots(figsize=(7, 4))
    for offset, metric in enumerate(metrics):
        ax.bar([i + offset * 0.26 for i in x], df[metric], width=0.26, label=metric)
    ax.set_xticks(list(x))
    ax.set_xticklabels(df["model"])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Skor")
    ax.set_title("Efek weightCol pada deteksi At-Risk")
    ax.legend(fontsize=9)
    save(fig, "02_class_weight.png")


def threshold_plot() -> None:
    df = read("07_threshold_sweep.csv")
    if df is None:
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(df["threshold"], df["at_risk_precision"], marker="o", label="Precision")
    ax.plot(df["threshold"], df["at_risk_recall"], marker="s", label="Recall")
    ax.plot(df["threshold"], df["at_risk_f1"], marker="^", label="F1")
    ax.set_xlabel("Threshold probabilitas At-Risk")
    ax.set_ylabel("Skor")
    ax.set_ylim(0, 1)
    ax.set_title("Sweep threshold pada data validation")
    ax.legend(ncol=3, fontsize=9)
    save(fig, "03_threshold_sweep.png")


def confusion_plot() -> None:
    df = read("07_confusion_tuned.csv")
    if df is None:
        return
    matrix = [[0, 0], [0, 0]]
    for row in df.itertuples(index=False):
        matrix[int(row.label)][int(row.prediction)] = int(row.count)
    fig, ax = plt.subplots(figsize=(4.5, 3.8))
    sns.heatmap(
        matrix, annot=True, fmt=",d", cmap="Blues", cbar=False, ax=ax,
        xticklabels=["Success", "At-Risk"], yticklabels=["Success", "At-Risk"],
    )
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Aktual")
    ax.set_title("Confusion matrix (threshold tuned)")
    save(fig, "04_confusion_matrix.png")


def importance_plot() -> None:
    df = read("07_final_importance.csv")
    if df is None:
        return
    top = df.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(top["feature"], top["importance"], color="#1565C0")
    ax.set_xlabel("Feature importance")
    ax.set_title("15 fitur terpenting model akhir")
    save(fig, "05_feature_importance.png")


def scalability_plot() -> None:
    df = read("08_scalability.csv")
    if df is None:
        return
    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax1.bar(df["factor"], df["train_seconds"], color="#90CAF9", label="Detik training")
    ax1.set_ylabel("Detik")
    ax2 = ax1.twinx()
    ax2.plot(df["factor"], df["at_risk_f1"], marker="o", color="#C62828", label="At-Risk F1")
    ax2.set_ylim(0, 1)
    ax2.set_ylabel("F1")
    ax1.set_title("Skalabilitas training Random Forest")
    save(fig, "06_scalability.png")


def label_distribution_plot() -> None:
    df = read("04_q1_label_distribution.csv")
    if df is None:
        return
    total = df.groupby("dataset")["n"].sum()
    risk = df[df["label_at_risk"] == 1].groupby("dataset")["n"].sum()
    pct = (risk / total * 100).reindex(["d30", "d60", "d120", "full"]).dropna()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(pct.index, pct.values, color=[CUTOFF_COLORS.get(k, "#777") for k in pct.index])
    ax.set_ylabel("At-Risk (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Proporsi At-Risk menurut batas waktu")
    save(fig, "07_label_by_cutoff.png")


def module_plot() -> None:
    df = read("04_q2_module_profile.csv")
    if df is None:
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(df["code_module"], df["at_risk_rate"], color="#EF6C00")
    ax.set_ylabel("Proporsi At-Risk")
    ax.set_title("Profil risiko per modul pada d60")
    save(fig, "08_module_risk.png")


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    for plot in (
        cutoff_plot,
        weight_plot,
        threshold_plot,
        confusion_plot,
        importance_plot,
        scalability_plot,
        label_distribution_plot,
        module_plot,
    ):
        plot()
    print(f"Visualisasi tersimpan di {OUT_DIR}")


if __name__ == "__main__":
    main()
