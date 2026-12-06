import pyarrow as pa


# Expected MerRec schema based on the inspected source shard.
MERREC_SCHEMA = {
    "user_id": pa.int64(),
    "stime": pa.timestamp("us"),
    "session_id": pa.string(),
    "sequence_id": pa.string(),
    "sequence_length": pa.int64(),
    "event_id": pa.string(),
    "item_id": pa.int64(),
    "product_id": pa.string(),
    "name": pa.string(),
    "price": pa.float64(),
    "c0_name": pa.string(),
    "c0_id": pa.int64(),
    "c1_name": pa.string(),
    "c1_id": pa.int64(),
    "c2_name": pa.string(),
    "c2_id": pa.int64(),
    "brand_name": pa.string(),
    "brand_id": pa.int64(),
    "item_condition_id": pa.int64(),
    "item_condition_name": pa.string(),
    "size_name": pa.string(),
    "size_id": pa.int64(),
    "color": pa.string(),
    "shipper_id": pa.int64(),
    "shipper_name": pa.string(),
}

VALID_EVENTS = {
    "item_view",
    "item_like",
    "item_add_to_cart_tap",
    "offer_make",
    "buy_start",
    "buy_comp",
}


def validate_schema(schema: pa.Schema) -> dict:
    """Validate incoming Parquet schema against the MerRec contract."""

    actual_fields = {field.name: field.type for field in schema}

    missing_columns = sorted(set(MERREC_SCHEMA) - set(actual_fields))
    unexpected_columns = sorted(set(actual_fields) - set(MERREC_SCHEMA))

    type_mismatches = {
        name: {
            "expected": str(expected_type),
            "actual": str(actual_fields[name]),
        }
        for name, expected_type in MERREC_SCHEMA.items()
        if name in actual_fields and actual_fields[name] != expected_type
    }

    return {
        "valid": not missing_columns and not type_mismatches,
        "missing_columns": missing_columns,
        "unexpected_columns": unexpected_columns,
        "type_mismatches": type_mismatches,
    }
