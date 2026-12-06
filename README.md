# MarketLens
## Marketplace Discovery & Recommendation Intelligence Platform

MarketLens is a non-commercial research and portfolio project using the MerRec dataset
(CC BY-NC 4.0; attribution required). It explores sequential recommendation and
content-based retrieval for C2C marketplace discovery.

### Locked project direction
- Dataset: selected MerRec Parquet shards; never download the full 166 GB corpus by default.
- Processing: PyArrow + DuckDB; Parquet-based Bronze/Silver/Gold layers.
- Primary recommendation target: `item_id` (provisional until cross-shard validation).
- Product grouping: retain `product_id`; do not treat it as interchangeable with `item_id`.
- Sequence key: `(user_id, sequence_id)`.
- Session key: `(user_id, session_id)`.
- Event ordering: `stime`, with deterministic tie handling documented during implementation.
- Preserve repeated interactions; flag incomplete/truncated sequences rather than silently repairing them.
- Baselines: popularity and co-visitation.
- Primary sequential model: SASRec.
- Cold-start/content retrieval: Sentence Transformers + FAISS.
- Ranking: feature-based reranking over retrieved candidates.
- Evaluation: chronological offline holdout; Recall@K, NDCG@K, MRR@K, coverage,
  long-tail coverage, cold-start slices and latency.
- Serving/UI: FastAPI and Streamlit.
- Orchestration: Prefect 3, introduced when the pipeline stages are ready.

### Important evaluation boundary
MerRec is historical interaction data. It does not establish true impression logs or
randomized experimental assignment. Do not claim causal A/B uplift or conventional CTR
prediction from this dataset.

### Local setup
Use Python 3.11+. Create a virtual environment and install only the dependency group
needed for the current phase. See `docs/SETUP.md`.

### Repository conventions
- Raw source data is not committed to Git.
- Generated data, model weights, indexes and local databases are not committed.
- Keep source code, tests, configs and documentation in Git.
- Do not put credentials or tokens in source files.
