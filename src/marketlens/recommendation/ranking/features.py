"""Candidate ranking feature construction."""
"""Candidate fusion and feature engineering for MarketLens."""

import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

from marketlens.recommendation.baselines.covisitation import (
    train_covisitation,
    train_product_popularity,
)
from marketlens.recommendation.sequential.sasrec import SASRec
from marketlens.recommendation.retrieval.faiss_index import (
    load_faiss_index,
    build_session_embedding,
    search_products,
)


PROJECT_ROOT = Path(__file__).resolve().parents[4]

SPLIT_DIR = PROJECT_ROOT / "data" / "gold" / "merrec" / "splits"
ARTIFACT_DIR = PROJECT_ROOT / "data" / "artifacts"
CONTENT_DIR = ARTIFACT_DIR / "content"
RANKING_DIR = ARTIFACT_DIR / "ranking"

TRAIN_FILE = SPLIT_DIR / "train.parquet"
VALIDATION_FILE = SPLIT_DIR / "validation.parquet"
TEST_FILE = SPLIT_DIR / "test.parquet"

SASREC_FILE = ARTIFACT_DIR / "sasrec_model.pt"
EMBEDDING_FILE = CONTENT_DIR / "product_embeddings.npy"

VALIDATION_FEATURE_FILE = RANKING_DIR / "validation_features.parquet"
TEST_FEATURE_FILE = RANKING_DIR / "test_features.parquet"
FEATURE_MANIFEST_FILE = RANKING_DIR / "feature_manifest.json"

DEVICE = torch.device("cpu")

TOP_K = 20
MAX_SEQUENCE_LENGTH = 50
CANDIDATE_BATCH_SIZE = 4096


# ---------------------------------------------------------
# DATA LOADING
# ---------------------------------------------------------

def load_sequences(path: Path) -> list:
    """Load sequence records from Parquet."""

    if not path.exists():
        raise FileNotFoundError(path)

    return pq.read_table(path).to_pylist()


def extract_sequence_events(sequence: dict) -> list:
    """Extract valid product/timestamp pairs in chronological order."""

    products = sequence["product_ids"]
    timestamps = sequence["timestamps"]

    if len(products) != len(timestamps):
        raise ValueError(
            "Product IDs and timestamps have different lengths."
        )

    events = [
        (product, timestamp)
        for product, timestamp in zip(products, timestamps)
        if product is not None and timestamp is not None
    ]

    events.sort(key=lambda event: event[1])

    return events


# ---------------------------------------------------------
# SASREC LOADING
# ---------------------------------------------------------

def load_sasrec():
    """Load the existing trained SASRec checkpoint."""

    if not SASREC_FILE.exists():
        raise FileNotFoundError(SASREC_FILE)

    checkpoint = torch.load(
        SASREC_FILE,
        map_location=DEVICE,
        weights_only=True,
    )

    product_to_id = checkpoint["product_to_id"]

    model = SASRec(
        num_items=checkpoint["num_items"],
        max_sequence_length=checkpoint["max_sequence_length"],
        embedding_dim=checkpoint["embedding_dim"],
        num_heads=checkpoint["num_heads"],
        num_layers=checkpoint["num_layers"],
        dropout=checkpoint["dropout"],
    ).to(DEVICE)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    id_to_product = {
        index: product
        for product, index in product_to_id.items()
    }

    return model, product_to_id, id_to_product


def generate_sasrec_candidates(
    history: list,
    model: SASRec,
    product_to_id: dict,
    id_to_product: dict,
) -> list:
    """Generate top-K candidates with their SASRec scores."""

    history_ids = [
        product_to_id[product]
        for product in history
        if product in product_to_id
    ]

    history_ids = history_ids[-MAX_SEQUENCE_LENGTH:]

    if not history_ids:
        return []

    input_ids = torch.tensor(
        [history_ids],
        dtype=torch.long,
        device=DEVICE,
    )

    with torch.no_grad():
        hidden_states = model.encode(input_ids)
        final_hidden = hidden_states[:, -1, :]

        catalog_ids = torch.arange(
            1,
            model.num_items,
            dtype=torch.long,
            device=DEVICE,
        )

        all_scores = []

        for start in range(
            0,
            len(catalog_ids),
            CANDIDATE_BATCH_SIZE,
        ):
            batch_ids = catalog_ids[
                start:start + CANDIDATE_BATCH_SIZE
            ]

            scores = model.score_items(
                final_hidden,
                batch_ids,
            ).squeeze(0)

            all_scores.append(scores)

        scores = torch.cat(all_scores)

        k = min(TOP_K, len(scores))

        top_scores, top_indices = torch.topk(
            scores,
            k=k,
        )

    candidates = []

    for score, index in zip(
        top_scores.cpu().tolist(),
        top_indices.cpu().tolist(),
    ):
        item_id = int(index) + 1

        candidates.append({
            "product_id": id_to_product[item_id],
            "sasrec_score": float(score),
        })

    return candidates


# ---------------------------------------------------------
# CO-VISITATION CANDIDATES
# ---------------------------------------------------------

def generate_covisitation_candidates(
    history: list,
    cooccurrence: dict,
) -> list:
    """Generate candidates from the most recent historical product."""

    context = next(
        (
            product
            for product in reversed(history)
            if product is not None
        ),
        None,
    )

    if context is None:
        return []

    neighbors = cooccurrence.get(context, Counter())

    return [
        {
            "product_id": product,
            "covisitation_score": float(score),
        }
        for product, score in neighbors.most_common(TOP_K)
    ]


# ---------------------------------------------------------
# CONTENT CANDIDATES
# ---------------------------------------------------------

def generate_content_candidates(
    history: list,
    prediction_time,
    content_index,
) -> list:
    """Generate temporally eligible semantic candidates."""

    if not history:
        return []

    try:
        query_embedding = build_session_embedding(
            history_product_ids=history,
            content_index=content_index,
            embeddings_path=EMBEDDING_FILE,
        )

        results = search_products(
            query_embedding=query_embedding,
            prediction_time=prediction_time,
            content_index=content_index,
            top_k=TOP_K,
        )

    except ValueError:
        return []

    return [
        {
            "product_id": result["product_id"],
            "content_score": float(result["similarity"]),
        }
        for result in results
    ]


# ---------------------------------------------------------
# PRODUCT FEATURES
# ---------------------------------------------------------

def build_product_metadata(
    popularity: Counter,
    content_index,
) -> dict:
    """Build metadata used by ranking features."""

    catalog = pd.DataFrame({
        "product_id": content_index.product_ids,
        "first_seen": pd.to_datetime(
            content_index.first_seen
        ),
    })

    metadata = {}

    for row in catalog.itertuples(index=False):
        product = row.product_id

        frequency = int(popularity.get(product, 0))

        metadata[product] = {
            "training_product_interactions": frequency,
            "log_popularity": math.log1p(frequency),
            "is_long_tail": int(1 <= frequency <= 5),
            "first_seen": row.first_seen,
        }

    return metadata


# ---------------------------------------------------------
# CANDIDATE FUSION
# ---------------------------------------------------------

def fuse_candidates(
    sasrec_candidates: list,
    covisitation_candidates: list,
    content_candidates: list,
) -> list:
    """Merge retrieval candidates using product_id."""

    fused = {}

    sources = [
        ("sasrec", sasrec_candidates),
        ("covisitation", covisitation_candidates),
        ("content", content_candidates),
    ]

    for source_name, candidates in sources:

        for rank, candidate in enumerate(candidates, start=1):

            product = candidate["product_id"]

            if product not in fused:
                fused[product] = {
                    "candidate_product_id": product,
                    "sasrec_score": np.nan,
                    "covisitation_score": np.nan,
                    "content_score": np.nan,
                    "sasrec_rank": np.nan,
                    "covisitation_rank": np.nan,
                    "content_rank": np.nan,
                    "source_count": 0,
                    "from_sasrec": 0,
                    "from_covisitation": 0,
                    "from_content": 0,
                }

            record = fused[product]

            record[f"{source_name}_rank"] = rank
            record[f"from_{source_name}"] = 1
            record["source_count"] += 1

            for score_name in (
                "sasrec_score",
                "covisitation_score",
                "content_score",
            ):
                if score_name in candidate:
                    record[score_name] = candidate[score_name]

    return list(fused.values())


# ---------------------------------------------------------
# FEATURE DATASET GENERATION
# ---------------------------------------------------------

def build_candidate_features(
    sequences: list,
    model,
    product_to_id: dict,
    id_to_product: dict,
    cooccurrence: dict,
    popularity: Counter,
    content_index,
    product_metadata: dict,
    split_name: str,
) -> pd.DataFrame:
    """Generate fused candidate features for a chronological split."""

    rows = []

    skipped_sequences = 0

    for sequence_number, sequence in enumerate(sequences, start=1):

        events = extract_sequence_events(sequence)

        if len(events) < 2:
            skipped_sequences += 1
            continue

        history_events = events[:-1]
        target_product, prediction_time = events[-1]

        history = [
            product
            for product, _ in history_events
        ]

        if not history:
            skipped_sequences += 1
            continue

        sasrec_candidates = generate_sasrec_candidates(
            history,
            model,
            product_to_id,
            id_to_product,
        )

        covisitation_candidates = generate_covisitation_candidates(
            history,
            cooccurrence,
        )

        content_candidates = generate_content_candidates(
            history,
            prediction_time,
            content_index,
        )

        candidates = fuse_candidates(
            sasrec_candidates,
            covisitation_candidates,
            content_candidates,
        )

        if not candidates:
            skipped_sequences += 1
            continue

        history_count = len(history)
        unique_history_count = len(set(history))

        history_embedding = None

        if any(
            candidate["from_content"]
            for candidate in candidates
        ):
            try:
                history_embedding = build_session_embedding(
                    history_product_ids=history,
                    content_index=content_index,
                    embeddings_path=EMBEDDING_FILE,
                )[0]
            except ValueError:
                pass

        for candidate in candidates:

            product = candidate["candidate_product_id"]

            metadata = product_metadata.get(product, {})

            first_seen = metadata.get("first_seen")

            if first_seen is not None:
                age_days = max(
                    0.0,
                    (
                        pd.Timestamp(prediction_time)
                        - pd.Timestamp(first_seen)
                    ).total_seconds() / 86400,
                )
            else:
                age_days = np.nan

            semantic_similarity = np.nan

            if history_embedding is not None:
                position = content_index.product_to_position.get(
                    product
                )

                if position is not None:
                    embedding = np.load(
                        EMBEDDING_FILE,
                        mmap_mode="r",
                    )[position]

                    semantic_similarity = float(
                        np.dot(history_embedding, embedding)
                    )

            candidate.update({
                "user_id": sequence["user_id"],
                "sequence_id": sequence["sequence_id"],
                "prediction_time": prediction_time,
                "target_product_id": target_product,

                "history_length": history_count,
                "unique_history_products": unique_history_count,

                "training_product_interactions": metadata.get(
                    "training_product_interactions",
                    0,
                ),

                "log_popularity": metadata.get(
                    "log_popularity",
                    0.0,
                ),

                "is_long_tail": metadata.get(
                    "is_long_tail",
                    0,
                ),

                "product_age_days": age_days,
                "history_semantic_similarity": semantic_similarity,

                "label": int(product == target_product),
                "split": split_name,
            })

            rows.append(candidate)

        if sequence_number % 500 == 0:
            print(
                f"{split_name}: processed "
                f"{sequence_number}/{len(sequences)} sequences",
                flush=True,
            )

    frame = pd.DataFrame(rows)

    if frame.empty:
        raise ValueError(
            f"No candidate features generated for {split_name}."
        )

    print(f"\n{split_name.upper()} FEATURE SUMMARY")
    print("------------------------------")
    print("Candidate rows:", len(frame))
    print("Unique sequences:", frame["sequence_id"].nunique())
    print("Positive candidates:", int(frame["label"].sum()))
    print("Skipped sequences:", skipped_sequences)
    print("Unique products:", frame["candidate_product_id"].nunique())

    return frame


# ---------------------------------------------------------
# PIPELINE
# ---------------------------------------------------------

def run_candidate_feature_pipeline() -> dict:
    """Build validation and test candidate feature datasets."""

    RANKING_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("\nLoading training data...")
    train = load_sequences(TRAIN_FILE)

    print("Loading validation data...")
    validation = load_sequences(VALIDATION_FILE)

    print("Loading test data...")
    test = load_sequences(TEST_FILE)

    print("\nLoading existing SASRec checkpoint...")
    model, product_to_id, id_to_product = load_sasrec()

    print("Building co-visitation statistics...")
    cooccurrence = train_covisitation(train)

    popularity = train_product_popularity(train)

    print("Loading FAISS index...")
    content_index = load_faiss_index()

    product_metadata = build_product_metadata(
        popularity,
        content_index,
    )

    print("\nGenerating validation features...")

    validation_features = build_candidate_features(
        sequences=validation,
        model=model,
        product_to_id=product_to_id,
        id_to_product=id_to_product,
        cooccurrence=cooccurrence,
        popularity=popularity,
        content_index=content_index,
        product_metadata=product_metadata,
        split_name="validation",
    )

    print("\nGenerating test features...")

    test_features = build_candidate_features(
        sequences=test,
        model=model,
        product_to_id=product_to_id,
        id_to_product=id_to_product,
        cooccurrence=cooccurrence,
        popularity=popularity,
        content_index=content_index,
        product_metadata=product_metadata,
        split_name="test",
    )

    validation_features.to_parquet(
        VALIDATION_FEATURE_FILE,
        index=False,
        compression="zstd",
    )

    test_features.to_parquet(
        TEST_FEATURE_FILE,
        index=False,
        compression="zstd",
    )

    feature_columns = [
        "sasrec_score",
        "covisitation_score",
        "content_score",
        "sasrec_rank",
        "covisitation_rank",
        "content_rank",
        "source_count",
        "from_sasrec",
        "from_covisitation",
        "from_content",
        "history_length",
        "unique_history_products",
        "training_product_interactions",
        "log_popularity",
        "is_long_tail",
        "product_age_days",
        "history_semantic_similarity",
    ]

    manifest = {
        "recommendation_entity": "product_id",
        "candidate_sources": [
            "SASRec",
            "co-visitation",
            "FAISS content retrieval",
        ],
        "candidate_limit_per_source": TOP_K,
        "feature_columns": feature_columns,
        "label_column": "label",
        "training_split": "validation",
        "evaluation_split": "test",
        "test_used_for_training": False,
        "validation_rows": len(validation_features),
        "test_rows": len(test_features),
    }

    FEATURE_MANIFEST_FILE.write_text(
        json.dumps(manifest, indent=4),
        encoding="utf-8",
    )

    print("\nCANDIDATE FEATURE PIPELINE COMPLETE")
    print("----------------------------------")
    print("Validation:", VALIDATION_FEATURE_FILE)
    print("Test:", TEST_FEATURE_FILE)
    print("Features:", len(feature_columns))

    return manifest


if __name__ == "__main__":
    print(
        json.dumps(
            run_candidate_feature_pipeline(),
            indent=4,
        )
    )