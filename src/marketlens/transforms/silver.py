"""Validated and normalized Silver transformations."""
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from marketlens.quality.checks import validate_records


PROJECT_ROOT = Path(__file__).resolve().parents[3]

BRONZE_FILE = (
    PROJECT_ROOT
    / "data"
    / "bronze"
    / "merrec"
    / "20230501_000000000000.parquet"
)

SILVER_DIR = PROJECT_ROOT / "data" / "silver" / "merrec"

SILVER_FILE = SILVER_DIR / "events.parquet"


def transform_silver() -> dict:
    """Transform validated Bronze events into Silver."""

    if not BRONZE_FILE.exists():
        raise FileNotFoundError(f"Bronze file missing: {BRONZE_FILE}")

    # Read Bronze without modifying the source.
    table = pq.read_table(BRONZE_FILE)
    df = table.to_pandas()

    # Apply established data quality rules.
    valid_records, rejected_records, quality_report = validate_records(df)

    # Silver contains only records passing critical validation.
    silver_df = valid_records.copy()

    # Derive a date column for analytical queries.
    silver_df["event_date"] = pd.to_datetime(
        silver_df["stime"]
    ).dt.date

    # Maintain source-level lineage.
    silver_df["source_file"] = BRONZE_FILE.name

    SILVER_DIR.mkdir(parents=True, exist_ok=True)

    # Write atomically to avoid publishing incomplete output.
    temporary_file = SILVER_FILE.with_suffix(".parquet.tmp")

    try:
        silver_table = pa.Table.from_pandas(
            silver_df,
            preserve_index=False,
        )

        pq.write_table(
            silver_table,
            temporary_file,
            compression="zstd",
        )

        temporary_file.replace(SILVER_FILE)

    except Exception:
        temporary_file.unlink(missing_ok=True)
        raise

    return {
        "status": "success",
        "source_records": len(df),
        "silver_records": len(silver_df),
        "quarantined_records": len(rejected_records),
        "preserved_duplicates": quality_report["exact_duplicate_rows"],
        "silver_columns": len(silver_df.columns),
        "output": str(SILVER_FILE),
    }