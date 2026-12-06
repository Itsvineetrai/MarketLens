"""Schema, null, key, event, timestamp and sequence-quality checks."""
import pandas as pd

from marketlens.contracts.merrec import VALID_EVENTS


REQUIRED_FIELDS = [
    "user_id",
    "stime",
    "session_id",
    "sequence_id",
    "event_id",
    "item_id",
    "product_id",
]


def validate_records(df: pd.DataFrame) -> tuple:
    """Separate invalid records from valid records without losing data."""

    data = df.copy()

    # Collect all rejection reasons for each record.
    reasons = pd.Series("", index=data.index, dtype="object")

    def add_reason(mask: pd.Series, reason: str) -> None:
        nonlocal reasons
        reasons.loc[mask] = reasons.loc[mask].apply(
            lambda current: f"{current}; {reason}" if current else reason
        )

    # Required field validation.
    for column in REQUIRED_FIELDS:
        add_reason(data[column].isna(), f"missing_{column}")

    # Event validation.
    add_reason(
        ~data["event_id"].isin(VALID_EVENTS),
        "invalid_event_type",
    )

    # Sequence length must be positive.
    add_reason(
        data["sequence_length"].isna()
        | (data["sequence_length"] <= 0),
        "invalid_sequence_length",
    )

    # Negative prices are invalid; zero prices are retained.
    add_reason(
        data["price"].notna() & (data["price"] < 0),
        "negative_price",
    )

    invalid_mask = reasons.ne("")

    valid_records = data.loc[~invalid_mask].copy()
    quarantined_records = data.loc[invalid_mask].copy()

    quarantined_records["rejection_reason"] = reasons.loc[invalid_mask]

    # Sequence inconsistencies are warnings, not automatic rejections.
    sequence_stats = (
        data.groupby(
            ["user_id", "sequence_id"],
            dropna=False,
        )
        .agg(
            actual_length=("event_id", "size"),
            declared_length=("sequence_length", "first"),
        )
    )

    mismatched_sequences = (
        sequence_stats["actual_length"]
        != sequence_stats["declared_length"]
    )

    report = {
        "total_records": len(data),
        "valid_records": len(valid_records),
        "quarantined_records": len(quarantined_records),
        "valid_percentage": round(
            len(valid_records) / len(data) * 100, 2
        ) if len(data) else 0,
        "rejection_reasons": (
            quarantined_records["rejection_reason"]
            .str.split("; ")
            .explode()
            .value_counts()
            .to_dict()
        ),
        "sequence_length_mismatches": int(
            mismatched_sequences.sum()
        ),
        "exact_duplicate_rows": int(data.duplicated().sum()),
        "missing_brand_records": int(data["brand_name"].isna().sum()),
    }

    return valid_records, quarantined_records, report