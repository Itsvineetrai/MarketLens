# Architecture (LOCKED)

## End-to-end flow
MerRec selected Parquet shards
→ raw landing
→ Bronze (source-preserving)
→ Silver (validated and normalized interactions/catalog)
→ Gold (sequences, item features, train/evaluation datasets)
→ popularity/co-visitation baselines
→ SASRec sequential candidates + content-vector candidates
→ candidate merge and feature-based ranking
→ offline evaluation
→ FastAPI recommendation service
→ Streamlit product/experiment-inspection dashboard.

## Layer responsibilities
- Raw: immutable downloaded source shards.
- Bronze: source rows plus ingestion metadata; no business transformations.
- Silver: typed, validated and standardized records; quality issues are flagged/quarantined.
- Gold: model-ready sequences, item catalog, feature tables and chronological splits.

## Key data semantics
- Keep `item_id` and `product_id` distinct.
- Use composite user-scoped sequence/session keys.
- Preserve repeated interactions.
- Validate sequence truncation and timestamp ties.
- Do not infer impressions from `item_view`.

## Resource constraints
Develop against selected shards and bounded samples. Do not load the full MerRec corpus
into RAM or download the complete corpus on the local 16 GB machine.
