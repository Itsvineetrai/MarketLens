# """Download or register selected MerRec source shards; implement idempotently."""

from pathlib import Path
from shutil import copy2

import pyarrow.parquet as pq

from marketlens.contracts.merrec import validate_schema


PROJECT_ROOT = Path(__file__).resolve().parents[3]

RAW_FILE = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "merrec"
    / "20230501_000000000000.parquet"
)

BRONZE_DIR = PROJECT_ROOT / "data" / "bronze" / "merrec"


def ingest_merrec() -> dict:
    """Validate and ingest a MerRec Parquet shard into Bronze."""

    if not RAW_FILE.exists():
        raise FileNotFoundError(
            f"Raw dataset not found: {RAW_FILE}"
        )

    parquet_file = pq.ParquetFile(RAW_FILE)
    schema_result = validate_schema(parquet_file.schema_arrow)

    if not schema_result["valid"]:
        raise ValueError(
            f"MerRec schema validation failed: {schema_result}"
        )

    BRONZE_DIR.mkdir(parents=True, exist_ok=True)

    destination = BRONZE_DIR / RAW_FILE.name

    # Make ingestion idempotent: do not overwrite an existing Bronze file.
    if destination.exists():
        existing = pq.ParquetFile(destination)

        if existing.metadata.num_rows != parquet_file.metadata.num_rows:
            raise ValueError(
                "Existing Bronze file has a different row count."
            )

        return {
            "status": "already_ingested",
            "source": str(RAW_FILE),
            "destination": str(destination),
            "rows": parquet_file.metadata.num_rows,
        }

    # Copy to a temporary file, then atomically publish the Bronze file.
    temporary_file = destination.with_suffix(".parquet.tmp")

    try:
        copy2(RAW_FILE, temporary_file)
        temporary_file.replace(destination)
    except Exception:
        temporary_file.unlink(missing_ok=True)
        raise

    return {
        "status": "success",
        "source": str(RAW_FILE),
        "destination": str(destination),
        "rows": parquet_file.metadata.num_rows,
        "schema_valid": schema_result["valid"],
    }