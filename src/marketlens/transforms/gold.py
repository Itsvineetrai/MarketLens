"""Model-ready Gold datasets and chronological splits."""
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


PROJECT_ROOT = Path(__file__).resolve().parents[3]

SILVER_FILE = (
    PROJECT_ROOT
    / "data"
    / "silver"
    / "merrec"
    / "events.parquet"
)

GOLD_DIR = PROJECT_ROOT / "data" / "gold" / "merrec"


def build_gold() -> dict:
    """Build item, session and user-sequence analytical datasets."""

    if not SILVER_FILE.exists():
        raise FileNotFoundError(f"Silver dataset missing: {SILVER_FILE}")

    df = pq.read_table(SILVER_FILE).to_pandas()

    # Ensure deterministic chronological ordering.
    df = df.sort_values(
        ["user_id", "sequence_id", "stime"],
        kind="stable",
    ).reset_index(drop=True)

    # --------------------------------------------------
    # 1. ITEM METRICS
    # --------------------------------------------------

    event_types = [
        "item_view",
        "item_like",
        "item_add_to_cart_tap",
        "offer_make",
        "buy_start",
        "buy_comp",
    ]

    item_metrics = (
        df.groupby(["item_id", "product_id"], dropna=False)
        .agg(
            event_count=("event_id", "size"),
            unique_users=("user_id", "nunique"),
            first_seen=("stime", "min"),
            last_seen=("stime", "max"),
        )
        .reset_index()
    )

    item_event_counts = (
        df.pivot_table(
            index=["item_id", "product_id"],
            columns="event_id",
            values="user_id",
            aggfunc="size",
            fill_value=0,
        )
        .reset_index()
    )

    item_metrics = item_metrics.merge(
        item_event_counts,
        on=["item_id", "product_id"],
        how="left",
    )

    for event in event_types:
        if event not in item_metrics.columns:
            item_metrics[event] = 0

    # --------------------------------------------------
    # 2. SESSION FEATURES
    # --------------------------------------------------

    session_keys = ["user_id", "session_id"]

    session_features = (
        df.groupby(session_keys, dropna=False)
        .agg(
            event_count=("event_id", "size"),
            unique_items=("item_id", "nunique"),
            unique_products=("product_id", "nunique"),
            sequence_count=("sequence_id", "nunique"),
            session_start=("stime", "min"),
            session_end=("stime", "max"),
        )
        .reset_index()
    )

    session_features["duration_seconds"] = (
        session_features["session_end"]
        - session_features["session_start"]
    ).dt.total_seconds()

    session_event_counts = (
        df.pivot_table(
            index=session_keys,
            columns="event_id",
            values="item_id",
            aggfunc="size",
            fill_value=0,
        )
        .reset_index()
    )

    session_features = session_features.merge(
        session_event_counts,
        on=session_keys,
        how="left",
    )

    for event in event_types:
        if event not in session_features.columns:
            session_features[event] = 0

    # --------------------------------------------------
    # 3. USER INTERACTION SEQUENCES
    # --------------------------------------------------

    user_sequences = (
        df.groupby(
            ["user_id", "sequence_id"],
            sort=False,
            dropna=False,
        )
        .agg(
            session_ids=("session_id", lambda x: list(pd.unique(x))),
            declared_length=("sequence_length", "first"),
            actual_length=("event_id", "size"),
            item_ids=("item_id", list),
            product_ids=("product_id", list),
            event_types=("event_id", list),
            timestamps=("stime", list),
            sequence_start=("stime", "min"),
            sequence_end=("stime", "max"),
        )
        .reset_index()
    )

    # --------------------------------------------------
    # WRITE GOLD OUTPUTS
    # --------------------------------------------------

    GOLD_DIR.mkdir(parents=True, exist_ok=True)

    outputs = {
        "item_metrics": item_metrics,
        "session_features": session_features,
        "user_sequences": user_sequences,
    }

    for name, data in outputs.items():
        destination = GOLD_DIR / f"{name}.parquet"
        temporary = destination.with_suffix(".parquet.tmp")

        try:
            table = pa.Table.from_pandas(
                data,
                preserve_index=False,
            )

            pq.write_table(
                table,
                temporary,
                compression="zstd",
            )

            temporary.replace(destination)

        except Exception:
            temporary.unlink(missing_ok=True)
            raise

    return {
        "status": "success",
        "source_records": len(df),
        "item_metrics_rows": len(item_metrics),
        "session_features_rows": len(session_features),
        "user_sequences_rows": len(user_sequences),
        "sequence_length_mismatches": int(
            (
                user_sequences["declared_length"]
                != user_sequences["actual_length"]
            ).sum()
        ),
        "outputs": [
            str(GOLD_DIR / f"{name}.parquet")
            for name in outputs
        ],
    }


if __name__ == "__main__":
    print(build_gold())