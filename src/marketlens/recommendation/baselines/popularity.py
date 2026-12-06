"""Global product popularity recommendation baseline."""

import json
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

from marketlens.evaluation.metrics import evaluate_ranking
from marketlens.evaluation.slices import evaluate_slices


PROJECT_ROOT = Path(__file__).resolve().parents[4]

SPLIT_DIR = PROJECT_ROOT / "data/gold/merrec/splits"
ARTIFACT_DIR = PROJECT_ROOT / "data/artifacts"

TRAIN_FILE = SPLIT_DIR / "train.parquet"
VALIDATION_FILE = SPLIT_DIR / "validation.parquet"

K_VALUES = (5, 10, 20)


def load_sequences(path: Path) -> list:
    """Load sequence records from Parquet."""

    if not path.exists():
        raise FileNotFoundError(path)

    return pq.read_table(path).to_pylist()


def train_popularity(train_sequences: list) -> Counter:
    """Calculate product interaction frequency from training data."""

    popularity = Counter()

    for sequence in train_sequences:
        products = sequence["product_ids"]

        popularity.update(
            product
            for product in products
            if product is not None
        )

    return popularity


def evaluate_popularity(
    popularity: Counter,
    validation_sequences: list,
) -> dict:
    """Evaluate popularity using chronological next-item targets."""

    catalog = set(popularity)

    top_products = [
        product
        for product, _ in popularity.most_common(max(K_VALUES))
    ]

    recommendations = []
    targets = []

    for sequence in validation_sequences:
        products = sequence["product_ids"]

        if not products or len(products) < 2:
            continue

        target = products[-1]

        if target is None:
            continue

        recommendations.append(top_products)
        targets.append(target)

    overall_metrics = evaluate_ranking(
        recommendations=recommendations,
        targets=targets,
        catalog=catalog,
        k_values=K_VALUES,
    )

    segment_metrics = evaluate_slices(
        recommendations=recommendations,
        targets=targets,
        catalog=catalog,
        popularity=popularity,
        k_values=K_VALUES,
    )

    return {
        "overall": overall_metrics,
        "segments": segment_metrics,
    }


def run_popularity_baseline() -> dict:
    """Train, evaluate, and save the popularity baseline."""

    train = load_sequences(TRAIN_FILE)
    validation = load_sequences(VALIDATION_FILE)

    popularity = train_popularity(train)

    metrics = evaluate_popularity(
        popularity=popularity,
        validation_sequences=validation,
    )

    result = {
        "model": "product_popularity",
        "recommendation_entity": "product_id",
        "evaluation_protocol": "chronological_next_item",
        "training_sequences": len(train),
        "validation_sequences": len(validation),
        "unique_training_products": len(popularity),
        "top_20_products": [
            {
                "product_id": product,
                "interactions": count,
            }
            for product, count in popularity.most_common(20)
        ],
        "metrics": metrics,
    }

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    output = ARTIFACT_DIR / "popularity_baseline.json"

    output.write_text(
        json.dumps(result, indent=4),
        encoding="utf-8",
    )

    return {
        "status": "success",
        "artifact": str(output),
        "metrics": metrics,
    }


if __name__ == "__main__":
    print(
        json.dumps(
            run_popularity_baseline(),
            indent=4,
        )
    )