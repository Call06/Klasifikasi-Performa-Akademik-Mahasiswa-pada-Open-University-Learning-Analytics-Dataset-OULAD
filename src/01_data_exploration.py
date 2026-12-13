"""01 - Eksplorasi awal: baca 7 tabel dari HDFS, skema, jumlah baris, missing, duplikasi."""

from oulad_common import (
    RAW_DIR,
    get_spark,
    missing_summary,
    read_raw,
    table_summary,
    write_csv,
)

TABLES = {
    "courses": ["code_module", "code_presentation"],
    "assessments": ["id_assessment"],
    "vle": ["id_site"],
    "studentInfo": ["code_module", "code_presentation", "id_student"],
    "studentRegistration": ["code_module", "code_presentation", "id_student"],
    "studentAssessment": ["id_assessment", "id_student"],
    "studentVle": [
        "code_module",
        "code_presentation",
        "id_student",
        "id_site",
        "date",
    ],
}


def main() -> None:
    spark = get_spark("01_data_exploration")
    print(f"Membaca data dari HDFS: {RAW_DIR}\n")

    summaries = []
    misses = []
    duplicates = []

    for name, key_cols in TABLES.items():
        df = read_raw(spark, name)
        summaries.append(table_summary(df, name))
        misses.append(missing_summary(df, name))

        n = df.count()
        dup_all = n - df.dropDuplicates().count()
        dup_key = n - df.dropDuplicates(key_cols).count()
        duplicates.append(
            {
                "table": name,
                "rows": n,
                "duplicate_rows_all_columns": dup_all,
                "duplicate_rows_key": dup_key,
                "key_columns": ", ".join(key_cols),
            }
        )

        print("=" * 78)
        print(f"{name}.csv | {n:,} baris | {len(df.columns)} kolom")
        df.printSchema()
        df.show(3, truncate=False)

    summary_df = spark.createDataFrame(summaries)
    missing_df = misses[0]
    for extra in misses[1:]:
        missing_df = missing_df.unionByName(extra)
    duplicates_df = spark.createDataFrame(duplicates)

    write_csv(summary_df, "01_table_summary")
    write_csv(missing_df, "01_missing_values")
    write_csv(duplicates_df, "01_duplicates")

    print("=" * 78)
    print("RINGKASAN TABEL")
    summary_df.show(truncate=False)
    print("MISSING VALUE (nilai '?' dibaca sebagai NULL)")
    missing_df.filter("missing > 0").orderBy(
        "table", missing_df.missing.desc()
    ).show(50, truncate=False)
    print("DUPLIKASI")
    duplicates_df.show(truncate=False)

    spark.stop()


if __name__ == "__main__":
    main()
