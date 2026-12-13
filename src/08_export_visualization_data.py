"""08 - Ekspor ringkasan hasil dari HDFS ke CSV lokal untuk visualisasi."""

import csv
import os
import traceback

from oulad_common import RESULTS_DIR, get_spark

LOCAL_DIR = "/app/outputs/analysis"


def main() -> None:
    spark = get_spark("08_export_visualization_data")
    os.makedirs(LOCAL_DIR, exist_ok=True)

    jvm = spark._jvm
    fs = jvm.org.apache.hadoop.fs.FileSystem.get(
        spark._jsc.hadoopConfiguration()
    )
    statuses = fs.listStatus(jvm.org.apache.hadoop.fs.Path(RESULTS_DIR))
    names = sorted(
        s.getPath().getName() for s in statuses if s.isDirectory()
    )

    manifest = []
    for name in names:
        path = f"{RESULTS_DIR}/{name}"
        try:
            df = spark.read.csv(path, header=True, inferSchema=True)
            rows = [r.asDict() for r in df.collect()]
            # Nama kolom hasil VectorAssembler memakai akhiran _imp/_idx; seragamkan.
            if rows and "feature" in rows[0]:
                for row in rows:
                    feature_name = str(row["feature"])
                    for suffix in ("_imp", "_idx"):
                        if feature_name.endswith(suffix):
                            feature_name = feature_name[: -len(suffix)]
                    row["feature"] = feature_name
            out_path = os.path.join(LOCAL_DIR, f"{name}.csv")
            with open(out_path, "w", newline="", encoding="utf-8") as f:
                if rows:
                    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                    writer.writeheader()
                    writer.writerows(rows)
                else:
                    f.write("")
            manifest.append(
                {"table": name, "rows": len(rows), "file": f"{name}.csv"}
            )
            print(f"Exported {name}: {len(rows)} baris")
        except Exception as exc:
            print(f"Lewati {name}: {exc}")
            traceback.print_exc()

    if manifest:
        with open(
            os.path.join(LOCAL_DIR, "manifest.csv"),
            "w",
            newline="",
            encoding="utf-8",
        ) as f:
            writer = csv.DictWriter(f, fieldnames=["table", "rows", "file"])
            writer.writeheader()
            writer.writerows(manifest)
        print(f"Manifest: {len(manifest)} tabel -> {LOCAL_DIR}")

    spark.stop()


if __name__ == "__main__":
    main()
