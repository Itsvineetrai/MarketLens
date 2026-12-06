"""Quarantine invalid records with reasons; never silently discard them."""

import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


PROJECT_ROOT = Path(__file__).resolve().parents[3]

QUARANTINE_DIR = PROJECT_ROOT / "data" / "warehouse" / "quarantine"
REPORT_DIR = PROJECT_ROOT / "data" / "warehouse" / "reports"


def persist_quality_results(
    quarantined_records: pd.DataFrame,
    report: dict,
) -> dict:
    """Persist rejected records and the corresponding quality report."""

    QUARANTINE_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    quarantine_path = (
        QUARANTINE_DIR / "merrec_rejected.parquet"
    )

    report_path = REPORT_DIR / "merrec_quality_report.json"

    # Preserve the schema even when there are zero rejected records.
    pq.write_table(
        pa.Table.from_pandas(
            quarantined_records,
            preserve_index=False,
        ),
        quarantine_path,
    )

    report_path.write_text(
        json.dumps(report, indent=4, default=str),
        encoding="utf-8",
    )

    return {
        "quarantine_file": str(quarantine_path),
        "report_file": str(report_path),
        "quarantined_records": len(quarantined_records),
    }