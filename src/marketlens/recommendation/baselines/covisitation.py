"""Co-visitation candidate generation baseline."""

import json
from collections import Counter, defaultdict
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


def train_covisitation(sequences: list) -> dict:
    """Build product-to-product co-occurrence statistics."""

    cooccurrence = defaultdict(Counter)

    for sequence in sequences:
        products = sequence["product_ids"]

        # Deduplicate products within each sequence.
        products = list(
            dict.fromkeys(
                product
                for product in products
                if product is not None
            )
        )

        for source in products:
            for target in products:
                if source != target:
                    cooccurrence[source][target] += 1

    return dict(cooccurrence)


def train_product_popularity(sequences: list) -> Counter:
    """Calculate product interaction frequency from training data."""

    popularity = Counter()

    for sequence in sequences:
        popularity.update(
            product
            for product in sequence["product_ids"]
            if product is not None
        )

    return popularity


def evaluate_covisitation(
    cooccurrence: dict,
    validation_sequences: list,
    catalog: set,
    popularity: Counter,
) -> dict:
    """Evaluate co-visitation using chronological next-item targets."""

    recommendations = []
    targets = []

    contexts_without_neighbors = 0
    evaluated_contexts = 0

    for sequence in validation_sequences:

        products = sequence["product_ids"]

        if not products or len(products) < 2:
            continue

        target = products[-1]

        if target is None:
            continue

        # Find the immediately preceding non-null product.
        context = next(
            (
                product
                for product in reversed(products[:-1])
                if product is not None
            ),
            None,
        )

        if context is None:
            continue

        evaluated_contexts += 1

        candidates = cooccurrence.get(context, Counter())

        if not candidates:
            contexts_without_neighbors += 1

        ranked_products = [
            product
            for product, _ in candidates.most_common(max(K_VALUES))
        ]

        recommendations.append(ranked_products)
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
        "context_statistics": {
            "evaluated_contexts": evaluated_contexts,
            "contexts_without_neighbors": contexts_without_neighbors,
            "context_coverage": (
                (evaluated_contexts - contexts_without_neighbors)
                / evaluated_contexts
                if evaluated_contexts
                else 0.0
            ),
        },
    }


def run_covisitation() -> dict:
    """Train, evaluate, and save the co-visitation baseline."""

    train = load_sequences(TRAIN_FILE)
    validation = load_sequences(VALIDATION_FILE)

    cooccurrence = train_covisitation(train)

    # Shared training popularity definition for evaluation segmentation.
    popularity = train_product_popularity(train)

    catalog = set(popularity)

    metrics = evaluate_covisitation(
        cooccurrence=cooccurrence,
        validation_sequences=validation,
        catalog=catalog,
        popularity=popularity,
    )

    result = {
        "model": "product_covisitation",
        "recommendation_entity": "product_id",
        "evaluation_protocol": "chronological_next_item",
        "training_sequences": len(train),
        "validation_sequences": len(validation),
        "products_with_neighbors": len(cooccurrence),
        "metrics": metrics,
    }

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    output = ARTIFACT_DIR / "covisitation_baseline.json"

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
            run_covisitation(),
            indent=4,
        )
    )