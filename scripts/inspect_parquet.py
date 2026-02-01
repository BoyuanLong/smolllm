#!/usr/bin/env python3
"""Inspect parquet file structure and sample data."""

import argparse
import pyarrow.parquet as pq


def inspect(file_path: str, num_rows: int = 5):
    """Inspect a parquet file."""
    parquet_file = pq.ParquetFile(file_path)

    print("=" * 60)
    print("METADATA")
    print("=" * 60)
    print(f"Num rows: {parquet_file.metadata.num_rows}")
    print(f"Num columns: {parquet_file.metadata.num_columns}")
    print(f"Num row groups: {parquet_file.metadata.num_row_groups}")

    print("\n" + "=" * 60)
    print("SCHEMA")
    print("=" * 60)
    print(parquet_file.schema_arrow)

    print("\n" + "=" * 60)
    print(f"SAMPLE DATA (first {num_rows} rows)")
    print("=" * 60)
    table = parquet_file.read()
    df = table.to_pandas()

    for i, row in df.head(num_rows).iterrows():
        print(f"\n--- Row {i} ---")
        for col in df.columns:
            value = row[col]
            if isinstance(value, str) and len(value) > 500:
                value = value[:500] + "..."
            print(f"{col}: {value}")


def main():
    parser = argparse.ArgumentParser(description="Inspect parquet file structure")
    parser.add_argument("file", help="Path to parquet file")
    parser.add_argument(
        "--num_rows", type=int, default=3, help="Number of sample rows to show (default: 3)"
    )
    args = parser.parse_args()

    inspect(args.file, args.num_rows)


if __name__ == "__main__":
    main()
