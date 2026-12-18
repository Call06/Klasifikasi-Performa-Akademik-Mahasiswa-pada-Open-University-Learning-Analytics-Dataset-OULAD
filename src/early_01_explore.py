"""E01 - Inspeksi skema dan volume tujuh tabel mentah OULAD."""

from early_common import save_json, save_rows_csv
from oulad_common import SCHEMAS, get_spark, read_raw


def main() -> None:
    spark = get_spark("E01_explore")
    rows = []
    for name in SCHEMAS:
        df = read_raw(spark, name)
        row = {
            "table": name,
            "rows": df.count(),
            "columns": len(df.columns),
            "column_names": ", ".join(df.columns),
        }
        rows.append(row)
        print(f"{name:20s} rows={row['rows']:>10,} columns={row['columns']}")
        df.limit(3).show(truncate=False)

    save_json(
        "early/01_exploration.json",
        {"tables": rows, "source": "hdfs:///oulad/raw", "schema_mode": "PERMISSIVE"},
    )
    path = save_rows_csv("early/01_table_summary.csv", rows)
    print(f"Ringkasan tersimpan: {path}")
    spark.stop()


if __name__ == "__main__":
    main()
