"""09 - Visualisasi hasil analisis dan evaluasi model (PNG 300 DPI)."""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

ANALYSIS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "outputs", "analysis")
OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "outputs", "visualizations")

sns.set_theme(style="whitegrid", context="paper")
plt.rcParams.update(
    {
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
    }
)

RESULT_COLORS = {
    "Distinction": "#2E7D32",
    "Pass": "#66BB6A",
    "Fail": "#EF6C00",
    "Withdrawn": "#C62828",
}
METRIC_COLORS = ["#1565C0", "#2E7D32", "#EF6C00"]


def read(name: str) -> pd.DataFrame | None:
    path = os.path.join(ANALYSIS_DIR, f"{name}.csv")
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        print(f"  (skip) {name}.csv tidak ada/kosong")
        return None
    df = pd.read_csv(path)
    if df.empty:
        print(f"  (skip) {name}.csv kosong")
        return None
    return df


def save(fig, filename: str) -> None:
    path = os.path.join(OUT_DIR, filename)
    fig.savefig(path)
    plt.close(fig)
    print(f"  -> {filename}")


def plot_class_distribution() -> None:
    df = read("02_result_overall")
    if df is None:
        return
    order = [c for c in ["Distinction", "Pass", "Fail", "Withdrawn"] if c in set(df.final_result)]
    df["final_result"] = pd.Categorical(df["final_result"], categories=order, ordered=True)
    df = df.sort_values("final_result")
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    bars = ax.bar(
        df.final_result.astype(str),
        df["count"],
        color=[RESULT_COLORS.get(x, "#78909C") for x in df.final_result.astype(str)],
        edgecolor="black",
        linewidth=0.4,
    )
    for bar, pct in zip(bars, df.pct):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{pct:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_title("Distribusi Hasil Akhir Mahasiswa (OULAD)")
    ax.set_xlabel("Kategori hasil akhir")
    ax.set_ylabel("Jumlah enrollment")
    save(fig, "01_class_distribution.png")


def plot_result_by_module() -> None:
    df = read("02_result_by_module")
    if df is None:
        return
    pivot = df.pivot(index="code_module", columns="final_result", values="pct").fillna(0)
    order = [c for c in ["Distinction", "Pass", "Fail", "Withdrawn"] if c in pivot.columns]
    pivot = pivot[order].sort_index()
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    bottom = pd.Series(0.0, index=pivot.index)
    for col in pivot.columns:
        ax.bar(
            pivot.index,
            pivot[col],
            bottom=bottom,
            label=col,
            color=RESULT_COLORS.get(col, "#78909C"),
            edgecolor="white",
            linewidth=0.4,
        )
        bottom += pivot[col]
    ax.set_title("Komposisi Hasil Akhir per Modul")
    ax.set_xlabel("Kode modul")
    ax.set_ylabel("Persentase enrollment (%)")
    ax.set_ylim(0, 100)
    ax.legend(title="Hasil akhir", ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    save(fig, "02_result_by_module.png")


def plot_vle_activity() -> None:
    df = read("02_vle_activity")
    if df is None:
        return
    df = df.sort_values("total_clicks", ascending=True).tail(12)
    fig, ax = plt.subplots(figsize=(7.4, 5.0))
    bars = ax.barh(df.activity_type, df.total_clicks, color="#1E88E5", edgecolor="black", linewidth=0.4)
    ax.set_xscale("log")
    for bar, value in zip(bars, df.total_clicks):
        ax.text(value * 1.08, bar.get_y() + bar.get_height() / 2, f"{value:,.0f}", va="center", fontsize=8)
    ax.set_title("Total Klik VLE per Tipe Aktivitas (skala log)")
    ax.set_xlabel("Total klik")
    ax.set_ylabel("Tipe aktivitas")
    ax.set_xlim(right=df.total_clicks.max() * 3)
    save(fig, "03_vle_activity.png")


def plot_ablation() -> None:
    df = read("05_ablation")
    if df is None:
        return
    cols = [c for c in ["accuracy", "weighted_f1", "macro_f1"] if c in df.columns]
    plot_df = df.melt(id_vars="scenario", value_vars=cols, var_name="metric", value_name="score")
    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    sns.barplot(
        data=plot_df,
        x="scenario",
        y="score",
        hue="metric",
        palette=METRIC_COLORS,
        ax=ax,
        edgecolor="black",
        linewidth=0.4,
    )
    ax.set_ylim(0, 1)
    ax.set_title("Ablation Study: Kontribusi Kelompok Fitur")
    ax.set_xlabel("Skenario fitur")
    ax.set_ylabel("Skor")
    ax.legend(title="Metrik", frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8, padding=2)
    save(fig, "04_ablation_metrics.png")


def plot_cutoff() -> None:
    df = read("05_cutoff")
    if df is None:
        return
    order = [s for s in ["Hari_60", "Hari_120", "Full_Course"] if s in set(df.scenario)]
    df["scenario"] = pd.Categorical(df.scenario, categories=order, ordered=True)
    df = df.sort_values("scenario")
    cols = [c for c in ["accuracy", "weighted_f1", "macro_f1"] if c in df.columns]
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for i, col in enumerate(cols):
        ax.plot(
            df.scenario.astype(str),
            df[col],
            marker="o",
            linewidth=2,
            color=METRIC_COLORS[i],
            label=col,
        )
        for x, y in zip(df.scenario.astype(str), df[col]):
            ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_title("Pengaruh Temporal Cutoff terhadap Performa")
    ax.set_xlabel("Batas waktu observasi")
    ax.set_ylabel("Skor")
    ax.legend(frameon=False, ncol=3)
    save(fig, "05_temporal_cutoff.png")


def plot_scalability() -> None:
    df = read("05_scalability")
    if df is None:
        return
    df = df.sort_values("fraction")
    labels = [f"{int(f * 100)}%" for f in df.fraction]
    fig, ax1 = plt.subplots(figsize=(7.4, 4.6))
    x = range(len(df))
    width = 0.36
    ax1.bar([i - width / 2 for i in x], df.etl_seconds, width, label="ETL & agregasi", color="#1565C0")
    ax1.bar([i + width / 2 for i in x], df.train_seconds, width, label="Pelatihan RF", color="#EF6C00")
    ax1.set_xticks(list(x))
    ax1.set_xticklabels(labels)
    ax1.set_xlabel("Proporsi data")
    ax1.set_ylabel("Waktu (detik)")
    ax1.set_title("Skalabilitas Waktu Pemrosesan Klaster Spark")

    ax2 = ax1.twinx()
    ax2.plot(list(x), df.accuracy, marker="o", color="#2E7D32", linewidth=2, label="Accuracy")
    ax2.set_ylim(0, 1)
    ax2.set_ylabel("Accuracy")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, frameon=False, loc="upper left")
    save(fig, "06_scalability.png")


def plot_confusion() -> None:
    df = read("07_analysis_confusion")
    if df is None:
        df = read("06_tuned_multiclass_confusion")
    if df is None:
        return
    pivot = df.pivot_table(index="label_name", columns="prediction_name", values="count", aggfunc="sum", fill_value=0)
    order = [c for c in ["Distinction", "Fail", "Pass", "Withdrawn"] if c in pivot.index]
    if order:
        cols = [c for c in order if c in pivot.columns]
        pivot = pivot.loc[order, cols]
    fig, ax = plt.subplots(figsize=(6.6, 5.2))
    sns.heatmap(pivot, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax, linewidths=0.5)
    ax.set_title("Confusion Matrix Model Terbaik (Data Uji)")
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Aktual")
    save(fig, "07_confusion_matrix.png")


def plot_feature_importance() -> None:
    df = read("07_analysis_importance")
    if df is None:
        df = read("05_ablation_importance_S3")
    if df is None:
        return
    df = df.sort_values("importance", ascending=True).tail(15)
    fig, ax = plt.subplots(figsize=(8.2, 5.6))
    bars = ax.barh(df.feature, df.importance, color="#6A1B9A", edgecolor="black", linewidth=0.3)
    for bar, value in zip(bars, df.importance):
        ax.text(value, bar.get_y() + bar.get_height() / 2, f" {value:.4f}", va="center", fontsize=8)
    ax.set_title("15 Fitur Paling Penting (Random Forest)")
    ax.set_xlabel("Feature importance")
    ax.set_ylabel("Fitur")
    save(fig, "08_feature_importance.png")


def plot_module_error() -> None:
    df = read("07_analysis_module_error")
    if df is None:
        return
    df = df.sort_values("error_pct", ascending=False)
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    bars = ax.bar(df.code_module, df.error_pct, color="#C62828", edgecolor="black", linewidth=0.4)
    for bar, value in zip(bars, df.error_pct):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{value:.1f}%", ha="center", va="bottom", fontsize=8)
    ax.set_title("Tingkat Kesalahan Prediksi per Modul")
    ax.set_xlabel("Kode modul")
    ax.set_ylabel("Error (%)")
    ax.set_ylim(0, max(df.error_pct) * 1.2)
    save(fig, "09_module_error.png")


def plot_class_metrics() -> None:
    df = read("07_analysis_per_class")
    if df is None:
        return
    plot_df = df.melt(id_vars="class_name", value_vars=["precision", "recall", "f1"], var_name="metric", value_name="score")
    fig, ax = plt.subplots(figsize=(7.8, 4.4))
    sns.barplot(data=plot_df, x="class_name", y="score", hue="metric", palette=METRIC_COLORS, ax=ax, edgecolor="black", linewidth=0.4)
    ax.set_ylim(0, 1)
    ax.set_title("Precision, Recall, dan F1 per Kelas")
    ax.set_xlabel("Kelas")
    ax.set_ylabel("Skor")
    ax.legend(title="Metrik", frameon=False, ncol=3)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", fontsize=7, padding=1)
    save(fig, "10_class_metrics.png")


def plot_imbalance() -> None:
    df = read("06_compare_multiclass")
    if df is None:
        df = read("06_compare_binary")
    if df is None:
        return
    cols = [c for c in ["weighted_f1", "macro_f1"] if c in df.columns]
    plot_df = df.melt(id_vars="model", value_vars=cols, var_name="metric", value_name="score")
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    sns.barplot(data=plot_df, x="model", y="score", hue="metric", palette=METRIC_COLORS[:2], ax=ax, edgecolor="black", linewidth=0.4)
    ax.set_ylim(0, 1)
    ax.set_title("Pengaruh weightCol terhadap Kelas Minoritas")
    ax.set_xlabel("Model")
    ax.set_ylabel("Skor")
    ax.legend(title="Metrik", frameon=False)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8, padding=1)
    save(fig, "11_imbalance_comparison.png")


def plot_registration() -> None:
    df = read("02_registration_bucket")
    if df is None:
        return
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    bars = ax.bar(df.registration_bucket, df.success_rate_pct, color="#00897B", edgecolor="black", linewidth=0.4)
    for bar, value in zip(bars, df.success_rate_pct):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{value:.1f}%", ha="center", va="bottom", fontsize=8)
    ax.set_title("Tingkat Keberhasilan berdasarkan Waktu Registrasi")
    ax.set_xlabel("Waktu registrasi")
    ax.set_ylabel("Success rate (%)")
    ax.set_ylim(0, max(df.success_rate_pct) * 1.25)
    save(fig, "12_registration.png")


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"Membuat visualisasi dari {ANALYSIS_DIR}")
    for fn in [
        plot_class_distribution,
        plot_result_by_module,
        plot_vle_activity,
        plot_ablation,
        plot_cutoff,
        plot_scalability,
        plot_confusion,
        plot_feature_importance,
        plot_module_error,
        plot_class_metrics,
        plot_imbalance,
        plot_registration,
    ]:
        try:
            fn()
        except Exception as exc:
            print(f"  (gagal) {fn.__name__}: {exc}")
    print(f"Selesai. Output: {OUT_DIR}")


if __name__ == "__main__":
    main()
