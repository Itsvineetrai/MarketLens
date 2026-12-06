"""Chronological train/validation/test split logic."""
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


PROJECT_ROOT = Path(__file__).resolve().parents[3]

SOURCE_FILE = (
    PROJECT_ROOT
    / "data"
    / "gold"
    / "merrec"
    / "user_sequences.parquet"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "gold" / "merrec" / "splits"


def create_temporal_splits() -> dict:
    """Create globally chronological, sequence-level data splits."""

    if not SOURCE_FILE.exists():
        raise FileNotFoundError(f"Gold sequences missing: {SOURCE_FILE}")

    df = pq.read_table(SOURCE_FILE).to_pandas()

    if df.empty:
        raise ValueError("Cannot split an empty sequence dataset.")

    df["sequence_end"] = pd.to_datetime(df["sequence_end"])

    if df["sequence_end"].isna().any():
        raise ValueError("Sequence end timestamps contain null values.")

    # Global chronological boundaries.
    train_cutoff = df["sequence_end"].quantile(0.80)
    validation_cutoff = df["sequence_end"].quantile(0.90)

    if train_cutoff >= validation_cutoff:
        raise ValueError("Invalid temporal split boundaries.")

    splits = {
        "train": df[df["sequence_end"] <= train_cutoff].copy(),
        "validation": df[
            (df["sequence_end"] > train_cutoff)
            & (df["sequence_end"] <= validation_cutoff)
        ].copy(),
        "test": df[df["sequence_end"] > validation_cutoff].copy(),
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results = {}

    for name, split_df in splits.items():
        destination = OUTPUT_DIR / f"{name}.parquet"
        temporary = destination.with_suffix(".parquet.tmp")

        try:
            pq.write_table(
                pa.Table.from_pandas(split_df, preserve_index=False),
                temporary,
                compression="zstd",
            )
            temporary.replace(destination)
        except Exception:
            temporary.unlink(missing_ok=True)
            raise

        results[name] = {
            "records": len(split_df),
            "minimum_timestamp": str(split_df["sequence_end"].min()),
            "maximum_timestamp": str(split_df["sequence_end"].max()),
            "output": str(destination),
        }

    # Enforce chronological isolation.
    assert (
        splits["train"]["sequence_end"].max()
        <= splits["validation"]["sequence_end"].min()
    )

    assert (
        splits["validation"]["sequence_end"].max()
        <= splits["test"]["sequence_end"].min()
    )

    return {
        "status": "success",
        "total_sequences": len(df),
        "train_cutoff": str(train_cutoff),
        "validation_cutoff": str(validation_cutoff),
        "splits": results,
    }


if __name__ == "__main__":
    print(create_temporal_splits())