"""Evaluate temporally-aware content-based product retrieval."""

import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from marketlens.evaluation.metrics import evaluate_ranking
from marketlens.evaluation.slices import evaluate_slices
from marketlens.recommendation.retrieval.faiss_index import (
    load_faiss_index,
    search_products,
)


# ---------------------------------------------------------
# PATHS AND CONFIGURATION
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[3]

SPLIT_DIR = PROJECT_ROOT / "data" / "gold" / "merrec" / "splits"

ARTIFACT_DIR = (
    PROJECT_ROOT / "data" / "artifacts" / "content"
)

TRAIN_FILE = SPLIT_DIR / "train.parquet"
VALIDATION_FILE = SPLIT_DIR / "validation.parquet"

EMBEDDING_FILE = ARTIFACT_DIR / "product_embeddings.npy"

METRICS_FILE = (
    ARTIFACT_DIR / "content_retrieval_metrics.json"
)

TOP_K = 20
K_VALUES = (5, 10, 20)

LONG_TAIL_THRESHOLD = 5


# ---------------------------------------------------------
# DATA LOADING
# ---------------------------------------------------------

def load_sequences(path: Path) -> list[dict]:
    """Load sequence records from a Parquet file."""

    if not path.exists():
        raise FileNotFoundError(
            f"Sequence file not found: {path}"
        )

    return pq.read_table(path).to_pylist()


def extract_sequence_events(sequence: dict) -> list[tuple]:
    """
    Return aligned (product_id, timestamp) pairs.

    Null product IDs and missing timestamps are excluded.
    Original event order is preserved.
    """

    product_ids = sequence["product_ids"]
    timestamps = sequence["timestamps"]

    if len(product_ids) != len(timestamps):
        raise ValueError(
            "Product IDs and timestamps have different lengths."
        )

    events = []

    for product_id, timestamp in zip(
        product_ids,
        timestamps,
    ):
        if product_id is None or timestamp is None:
            continue

        events.append(
            (str(product_id), timestamp)
        )

    return events


# ---------------------------------------------------------
# TRAINING CATALOG
# ---------------------------------------------------------

def build_training_catalog(
    train_sequences: list[dict],
) -> tuple[set, Counter]:
    """
    Build the training product catalog and popularity counts.

    Popularity is measured using training product interactions.
    """

    popularity = Counter()

    for sequence in train_sequences:
        for product_id in sequence["product_ids"]:

            if product_id is not None:
                popularity[str(product_id)] += 1

    catalog = set(popularity.keys())

    return catalog, popularity


# ---------------------------------------------------------
# COMMON VALIDATION COHORT
# ---------------------------------------------------------

def build_common_validation_cohort(
    validation_sequences: list[dict],
    training_catalog: set,
) -> list[dict]:
    """
    Match the SASRec and co-visitation validation cohort.

    Eligibility:
        1. At least two non-null product interactions.
        2. At least one historical product exists in training.

    The target is the final non-null product.
    """

    cohort = []

    for sequence in validation_sequences:

        events = extract_sequence_events(sequence)

        if len(events) < 2:
            continue

        history = [
            product_id
            for product_id, _ in events[:-1]
        ]

        target_product, target_timestamp = events[-1]

        # Match the existing SASRec common-cohort rule.
        if not any(
            product_id in training_catalog
            for product_id in history
        ):
            continue

        cohort.append(
            {
                "user_id": sequence["user_id"],
                "sequence_id": sequence["sequence_id"],
                "history": history,
                "target": target_product,
                "prediction_time": target_timestamp,
            }
        )

    return cohort


# ---------------------------------------------------------
# SESSION EMBEDDING
# ---------------------------------------------------------

def build_query_embedding(
    history: list[str],
    product_to_position: dict,
    embeddings: np.ndarray,
) -> np.ndarray:
    """
    Build a normalized session embedding using mean pooling.

    Only historical products are used.
    The target product is never included.
    """

    positions = [
        product_to_position[product_id]
        for product_id in history
        if product_id in product_to_position
    ]

    if not positions:
        raise ValueError(
            "No historical product embeddings available."
        )

    history_vectors = np.asarray(
        embeddings[positions],
        dtype=np.float32,
    )

    query = history_vectors.mean(
        axis=0,
        dtype=np.float32,
    )

    norm = np.linalg.norm(query)

    if not np.isfinite(norm) or norm == 0:
        raise ValueError(
            "Invalid session embedding."
        )

    query /= norm

    return np.ascontiguousarray(
        query.reshape(1, -1),
        dtype=np.float32,
    )


# ---------------------------------------------------------
# CONTENT RETRIEVAL
# ---------------------------------------------------------

def generate_recommendations(
    cohort: list[dict],
    content_index,
    embeddings: np.ndarray,
) -> tuple[list[list[str]], list[str], dict]:
    """
    Generate temporally valid recommendations.

    Candidate eligibility:
        first_seen < prediction_time

    Future products are never recommended.
    """

    recommendations = []
    targets = []

    statistics = {
        "evaluated_sequences": 0,
        "empty_history_embeddings": 0,
        "targets_available_at_prediction": 0,
        "targets_unavailable_at_prediction": 0,
        "total_recommendations": 0,
    }

    for position, record in enumerate(cohort, start=1):

        history = record["history"]
        target = record["target"]
        prediction_time = record["prediction_time"]

        query = build_query_embedding(
            history=history,
            product_to_position=content_index.product_to_position,
            embeddings=embeddings,
        )

        results = search_products(
            query_embedding=query,
            prediction_time=prediction_time,
            content_index=content_index,
            top_k=TOP_K,
        )

        recommended_products = [
            result["product_id"]
            for result in results
        ]

        recommendations.append(
            recommended_products
        )

        targets.append(target)

        # Check whether the target was available at prediction time.
        target_position = (
            content_index.product_to_position.get(target)
        )

        if target_position is None:
            statistics[
                "targets_unavailable_at_prediction"
            ] += 1

        elif (
            content_index.first_seen[target_position]
            < np.datetime64(prediction_time)
        ):
            statistics[
                "targets_available_at_prediction"
            ] += 1

        else:
            statistics[
                "targets_unavailable_at_prediction"
            ] += 1

        statistics["evaluated_sequences"] += 1

        statistics["total_recommendations"] += len(
            recommended_products
        )

        if position % 250 == 0:
            print(
                f"Processed {position}/{len(cohort)} "
                f"validation sequences"
            )

    return recommendations, targets, statistics


# ---------------------------------------------------------
# EVALUATION
# ---------------------------------------------------------

def evaluate_content_retrieval(
    recommendations: list[list[str]],
    targets: list[str],
    training_catalog: set,
    popularity: Counter,
) -> dict:
    """Calculate overall and segment-based ranking metrics."""

    overall = evaluate_ranking(
        recommendations=recommendations,
        targets=targets,
        catalog=training_catalog,
        k_values=K_VALUES,
    )

    segments = evaluate_slices(
        recommendations=recommendations,
        targets=targets,
        catalog=training_catalog,
        popularity=popularity,
        k_values=K_VALUES,
        long_tail_threshold=LONG_TAIL_THRESHOLD,
    )

    return {
        "overall": overall,
        "segments": segments,
    }


# ---------------------------------------------------------
# ARTIFACT PERSISTENCE
# ---------------------------------------------------------

def save_metrics(metrics: dict) -> None:
    """Persist evaluation results as JSON."""

    ARTIFACT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_file = METRICS_FILE.with_suffix(
        ".json.tmp"
    )

    with open(
        temporary_file,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            metrics,
            file,
            indent=4,
            default=str,
        )

    temporary_file.replace(METRICS_FILE)


# ---------------------------------------------------------
# MAIN PIPELINE
# ---------------------------------------------------------

def run_content_retrieval() -> dict:

    start_time = time.time()

    print("\nCONTENT RETRIEVAL EVALUATION")
    print("=" * 55)

    # 1. Load chronological splits.
    print("\n[1/6] Loading training and validation sequences...")

    train_sequences = load_sequences(
        TRAIN_FILE
    )

    validation_sequences = load_sequences(
        VALIDATION_FILE
    )

    print("Training sequences:", len(train_sequences))
    print("Validation sequences:", len(validation_sequences))

    # 2. Build training catalog and popularity.
    print("\n[2/6] Building training catalog...")

    training_catalog, popularity = build_training_catalog(
        train_sequences
    )

    print("Training products:", len(training_catalog))

    # 3. Reconstruct common validation cohort.
    print("\n[3/6] Building common validation cohort...")

    cohort = build_common_validation_cohort(
        validation_sequences,
        training_catalog,
    )

    print("Common validation targets:", len(cohort))

    if not cohort:
        raise RuntimeError(
            "No eligible validation targets found."
        )

    # 4. Load persisted FAISS index.
    print("\n[4/6] Loading FAISS index...")

    content_index = load_faiss_index()

    embeddings = np.load(
        EMBEDDING_FILE,
        mmap_mode="r",
    )

    if embeddings.shape[0] != len(
        content_index.product_ids
    ):
        raise ValueError(
            "Embedding matrix and FAISS mapping are misaligned."
        )

    # 5. Generate recommendations.
    print("\n[5/6] Generating recommendations...")

    recommendations, targets, statistics = (
        generate_recommendations(
            cohort=cohort,
            content_index=content_index,
            embeddings=embeddings,
        )
    )

    # 6. Evaluate.
    print("\n[6/6] Calculating ranking metrics...")

    evaluation = evaluate_content_retrieval(
        recommendations=recommendations,
        targets=targets,
        training_catalog=training_catalog,
        popularity=popularity,
    )

    elapsed_seconds = time.time() - start_time

    metrics = {
        "model": "content_based_faiss",
        "index_type": "IndexFlatIP",
        "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
        "query_strategy": "mean_pooled_history_embeddings",
        "temporal_rule": "first_seen < prediction_time",
        "long_tail_definition": {
            "frequency_column": "training_product_interactions",
            "maximum_interactions": LONG_TAIL_THRESHOLD,
            "minimum_interactions": 1,
        },
        "cohort": {
            "training_sequences": len(train_sequences),
            "validation_sequences": len(validation_sequences),
            "common_validation_targets": len(cohort),
            "training_catalog_products": len(training_catalog),
            "content_catalog_products": len(
                content_index.product_ids
            ),
        },
        "retrieval_statistics": statistics,
        "evaluation": evaluation,
        "runtime_seconds": round(elapsed_seconds, 2),
    }

    save_metrics(metrics)

    # Final report.
    print("\n" + "=" * 55)
    print("CONTENT RETRIEVAL RESULTS")
    print("=" * 55)

    print(
        "Evaluated targets:",
        statistics["evaluated_sequences"],
    )

    print(
        "Targets available at prediction:",
        statistics["targets_available_at_prediction"],
    )

    print(
        "Targets unavailable at prediction:",
        statistics["targets_unavailable_at_prediction"],
    )

    print("\nOVERALL METRICS")

    for metric, value in evaluation["overall"].items():

        if isinstance(value, float):
            print(f"{metric}: {value:.6f}")

        else:
            print(f"{metric}: {value}")

    print("\nSEGMENT METRICS")

    for segment, values in evaluation["segments"].items():

        print(f"\n{segment}")

        for metric, value in values.items():

            if isinstance(value, float):
                print(f"  {metric}: {value:.6f}")

            else:
                print(f"  {metric}: {value}")

    print("\nRuntime:", round(elapsed_seconds, 2), "seconds")
    print("Metrics saved:", METRICS_FILE)

    return metrics


if __name__ == "__main__":
    run_content_retrieval()