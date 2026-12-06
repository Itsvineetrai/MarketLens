"""Feature-based candidate reranking."""
"""Feature-based candidate reranking for MarketLens."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


PROJECT_ROOT = Path(__file__).resolve().parents[4]

RANKING_DIR = PROJECT_ROOT / "data" / "artifacts" / "ranking"
SPLIT_DIR = PROJECT_ROOT / "data" / "gold" / "merrec" / "splits"
ARTIFACT_DIR = PROJECT_ROOT / "data" / "artifacts"

VALIDATION_FILE = RANKING_DIR / "validation_features.parquet"
TEST_FILE = RANKING_DIR / "test_features.parquet"

MODEL_FILE = RANKING_DIR / "reranker.pt"
METRICS_FILE = RANKING_DIR / "reranker_metrics.json"

DEVICE = torch.device("cpu")

FEATURE_COLUMNS = [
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

GROUP_COLUMNS = ["user_id", "sequence_id"]

TARGET_COLUMN = "target_product_id"
CANDIDATE_COLUMN = "candidate_product_id"
LABEL_COLUMN = "label"

SEED = 42
EPOCHS = 20
BATCH_SIZE = 2048
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001
TOP_K_VALUES = (5, 10, 20)


# ---------------------------------------------------------
# MODEL
# ---------------------------------------------------------

class CandidateReranker(nn.Module):
    """Lightweight logistic regression relevance model."""

    def __init__(self, input_dim: int):
        super().__init__()

        self.linear = nn.Linear(input_dim, 1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.linear(features).squeeze(-1)


# ---------------------------------------------------------
# FEATURE PREPROCESSING
# ---------------------------------------------------------

def prepare_features(
    frame: pd.DataFrame,
    means: np.ndarray | None = None,
    stds: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Impute and standardize candidate features."""

    missing = [
        column
        for column in FEATURE_COLUMNS
        if column not in frame.columns
    ]

    if missing:
        raise ValueError(
            f"Missing ranking features: {missing}"
        )

    values = frame[FEATURE_COLUMNS].copy()

    values = values.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    # Missing source scores/ranks indicate that the candidate
    # was not retrieved by that particular source.
    values = values.fillna(0.0)

    matrix = values.to_numpy(dtype=np.float32)

    if not np.isfinite(matrix).all():
        raise ValueError(
            "Non-finite values remain after feature imputation."
        )

    if means is None:
        means = matrix.mean(axis=0)

    if stds is None:
        stds = matrix.std(axis=0)

    # Constant features must not cause division by zero.
    stds = np.where(stds < 1e-8, 1.0, stds)

    matrix = (matrix - means) / stds

    return matrix, means, stds


# ---------------------------------------------------------
# TRAINING
# ---------------------------------------------------------

def train_reranker(
    validation: pd.DataFrame,
) -> tuple[CandidateReranker, np.ndarray, np.ndarray]:
    """Train reranker using validation candidate labels."""

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    features, means, stds = prepare_features(validation)

    labels = validation[LABEL_COLUMN].to_numpy(
        dtype=np.float32
    )

    positive_count = int(labels.sum())
    negative_count = len(labels) - positive_count

    if positive_count == 0:
        raise ValueError(
            "Validation data contains no positive candidates."
        )

    if negative_count == 0:
        raise ValueError(
            "Validation data contains no negative candidates."
        )

    print("\nRERANKER TRAINING")
    print("-----------------")
    print("Candidate rows:", len(validation))
    print("Positive candidates:", positive_count)
    print("Negative candidates:", negative_count)
    print("Positive rate:", round(labels.mean(), 6))

    x_tensor = torch.tensor(
        features,
        dtype=torch.float32,
    )

    y_tensor = torch.tensor(
        labels,
        dtype=torch.float32,
    )

    dataset = TensorDataset(
        x_tensor,
        y_tensor,
    )

    generator = torch.Generator()
    generator.manual_seed(SEED)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
        num_workers=0,
    )

    model = CandidateReranker(
        input_dim=len(FEATURE_COLUMNS)
    ).to(DEVICE)

    # Compensate for the strong class imbalance.
    positive_weight = torch.tensor(
        [negative_count / positive_count],
        dtype=torch.float32,
    )

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=positive_weight
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    for epoch in range(EPOCHS):

        model.train()

        total_loss = 0.0
        total_examples = 0

        for batch_x, batch_y in loader:

            batch_x = batch_x.to(DEVICE)
            batch_y = batch_y.to(DEVICE)

            optimizer.zero_grad()

            logits = model(batch_x)

            loss = criterion(
                logits,
                batch_y,
            )

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(batch_y)
            total_examples += len(batch_y)

        epoch_loss = total_loss / total_examples

        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} "
            f"| Loss: {epoch_loss:.6f}",
            flush=True,
        )

    return model, means, stds


# ---------------------------------------------------------
# RANKING
# ---------------------------------------------------------

def reciprocal_rank_fusion(frame: pd.DataFrame) -> np.ndarray:
    """Calculate a non-ML fusion baseline using source ranks."""

    scores = np.zeros(len(frame), dtype=np.float64)

    for source in (
        "sasrec_rank",
        "covisitation_rank",
        "content_rank",
    ):
        ranks = frame[source].to_numpy(dtype=np.float64)

        valid = np.isfinite(ranks) & (ranks > 0)

        scores[valid] += 1.0 / (60.0 + ranks[valid])

    return scores


def rank_candidates(
    frame: pd.DataFrame,
    scores: np.ndarray,
) -> dict[tuple, list]:
    """Rank candidates and retain their composite sequence keys."""

    if len(frame) != len(scores):
        raise ValueError(
            "Number of scores must match number of candidate rows."
        )

    ranked = frame[GROUP_COLUMNS + [CANDIDATE_COLUMN]].copy()
    ranked["_score"] = scores

    ranked = ranked.sort_values(
        GROUP_COLUMNS + ["_score", CANDIDATE_COLUMN],
        ascending=[True, True, False, True],
        kind="mergesort",
    )

    recommendations = {}

    for key, group in ranked.groupby(
        GROUP_COLUMNS,
        sort=False,
    ):
        if not isinstance(key, tuple):
            key = (key,)

        recommendations[key] = group[CANDIDATE_COLUMN].tolist()

    return recommendations

# ---------------------------------------------------------
# EVALUATION
# ---------------------------------------------------------

def calculate_metrics(
    recommendations: list[list],
    targets: list,
    catalog: set,
    popularity: Counter,
) -> dict:
    """Calculate ranking and segment metrics."""

    from marketlens.evaluation.metrics import evaluate_ranking

    from marketlens.evaluation.slices import evaluate_slices

    overall = evaluate_ranking(
        recommendations=recommendations,
        targets=targets,
        catalog=catalog,
        k_values=TOP_K_VALUES,
    )

    slices = evaluate_slices(
        recommendations=recommendations,
        targets=targets,
        catalog=catalog,
        popularity=popularity,
        k_values=TOP_K_VALUES,
    )

    return {
        "overall": overall,
        "slices": slices,
    }


def evaluate_candidate_recall(
    frame: pd.DataFrame,
) -> dict:
    """Measure the upper bound imposed by candidate generation."""

    grouped = frame.groupby(
        GROUP_COLUMNS,
        sort=False,
    )

    hits = 0

    for _, group in grouped:
        hits += int(group[LABEL_COLUMN].any())

    return {
        "candidate_sequences": int(grouped.ngroups),
        "candidate_hit_sequences": hits,
        "candidate_recall": (
            hits / grouped.ngroups
            if grouped.ngroups else 0.0
        ),
    }
def paired_bootstrap_comparison(
    reranker_recommendations: list[list],
    rrf_recommendations: list[list],
    targets: list,
    k: int = 20,
    n_bootstrap: int = 10_000,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict:
    """
    Paired bootstrap comparison of reranker against RRF.

    Computes per-sequence:
        - Recall@K
        - NDCG@K
        - MRR@K

    Returns confidence intervals for the paired differences.
    Positive differences favor the reranker.
    """

    if not (
        len(reranker_recommendations)
        == len(rrf_recommendations)
        == len(targets)
    ):
        raise ValueError(
            "Recommendation and target counts must match."
        )

    n = len(targets)

    if n == 0:
        raise ValueError("No test sequences available.")

    def calculate_per_sequence_metrics(
        recommendations: list[list],
    ) -> np.ndarray:

        results = np.zeros((n, 3), dtype=np.float64)

        for i, (ranking, target) in enumerate(
            zip(recommendations, targets)
        ):
            top_k = ranking[:k]

            try:
                rank = top_k.index(target) + 1
            except ValueError:
                rank = None

            if rank is not None:
                results[i, 0] = 1.0
                results[i, 1] = 1.0 / np.log2(rank + 1)
                results[i, 2] = 1.0 / rank

        return results

    # Per-sequence outcomes.
    reranker_values = calculate_per_sequence_metrics(
        reranker_recommendations
    )

    rrf_values = calculate_per_sequence_metrics(
        rrf_recommendations
    )

    # Paired differences: same sequence on both models.
    differences = reranker_values - rrf_values

    metric_names = [
        f"recall_at_{k}",
        f"ndcg_at_{k}",
        f"mrr_at_{k}",
    ]

    rng = np.random.default_rng(seed)

    bootstrap_means = np.empty(
        (n_bootstrap, 3),
        dtype=np.float64,
    )

    for b in range(n_bootstrap):
        indices = rng.integers(
            0,
            n,
            size=n,
        )

        bootstrap_means[b] = differences[
            indices
        ].mean(axis=0)

    alpha = 1.0 - confidence

    lower = np.quantile(
        bootstrap_means,
        alpha / 2,
        axis=0,
    )

    upper = np.quantile(
        bootstrap_means,
        1 - alpha / 2,
        axis=0,
    )

    observed = differences.mean(axis=0)

    results = {}

    for i, metric in enumerate(metric_names):
        results[metric] = {
            "reranker_minus_rrf": float(observed[i]),
            "confidence_level": confidence,
            "ci_lower": float(lower[i]),
            "ci_upper": float(upper[i]),
            "significant_at_confidence_level": bool(
                lower[i] > 0 or upper[i] < 0
            ),
        }

    return {
        "evaluated_sequences": n,
        "bootstrap_samples": n_bootstrap,
        "method": "paired_percentile_bootstrap",
        "comparison": "reranker_minus_rrf",
        "metrics": results,
    }

def evaluate_model(
    frame: pd.DataFrame,
    model: CandidateReranker,
    means: np.ndarray,
    stds: np.ndarray,
    catalog: set,
    popularity: Counter,
) -> dict:
    """Evaluate reranker and RRF with key-based alignment and paired bootstrap."""

    # --------------------------------------------------
    # 1. Prepare candidate features
    # --------------------------------------------------

    features, _, _ = prepare_features(
        frame,
        means=means,
        stds=stds,
    )

    # --------------------------------------------------
    # 2. Generate reranker scores
    # --------------------------------------------------

    model.eval()

    with torch.no_grad():
        logits = model(
            torch.tensor(
                features,
                dtype=torch.float32,
                device=DEVICE,
            )
        )

        reranker_scores = torch.sigmoid(
            logits
        ).cpu().numpy()

    # --------------------------------------------------
    # 3. Generate reciprocal rank fusion scores
    # --------------------------------------------------

    rrf_scores = reciprocal_rank_fusion(frame)

    # --------------------------------------------------
    # 4. Rank candidates
    # --------------------------------------------------

    reranker_recommendations = rank_candidates(
        frame,
        reranker_scores,
    )

    rrf_recommendations = rank_candidates(
        frame,
        rrf_scores,
    )

    # --------------------------------------------------
    # 5. Build targets using composite sequence keys
    # --------------------------------------------------

    targets_by_group = {}

    for key, group in frame.groupby(
        GROUP_COLUMNS,
        sort=True,
    ):
        if not isinstance(key, tuple):
            key = (key,)

        unique_targets = group[TARGET_COLUMN].unique()

        if len(unique_targets) != 1:
            raise ValueError(
                f"Inconsistent targets for sequence {key}: "
                f"{unique_targets}"
            )

        targets_by_group[key] = unique_targets[0]

    # --------------------------------------------------
    # 6. Validate recommendation-target alignment
    # --------------------------------------------------

    expected_keys = set(targets_by_group)

    if set(reranker_recommendations) != expected_keys:
        raise ValueError(
            "Reranker recommendation groups do not match target groups."
        )

    if set(rrf_recommendations) != expected_keys:
        raise ValueError(
            "RRF recommendation groups do not match target groups."
        )

    # --------------------------------------------------
    # 7. Align recommendations and targets
    # --------------------------------------------------

    ordered_keys = list(targets_by_group)

    targets = [
        targets_by_group[key]
        for key in ordered_keys
    ]

    reranker_lists = [
        reranker_recommendations[key]
        for key in ordered_keys
    ]

    rrf_lists = [
        rrf_recommendations[key]
        for key in ordered_keys
    ]

    # --------------------------------------------------
    # 8. Calculate ranking metrics
    # --------------------------------------------------

    reranker_metrics = calculate_metrics(
        reranker_lists,
        targets,
        catalog,
        popularity,
    )

    rrf_metrics = calculate_metrics(
        rrf_lists,
        targets,
        catalog,
        popularity,
    )

    # --------------------------------------------------
    # 9. Calculate paired bootstrap confidence intervals
    # --------------------------------------------------

    bootstrap_results = paired_bootstrap_comparison(
        reranker_recommendations=reranker_lists,
        rrf_recommendations=rrf_lists,
        targets=targets,
        k=20,
        n_bootstrap=10_000,
        confidence=0.95,
        seed=42,
    )

    # --------------------------------------------------
    # 10. Return complete evaluation
    # --------------------------------------------------

    return {
        "candidate_generation": evaluate_candidate_recall(
            frame
        ),

        "reranker": reranker_metrics,

        "reciprocal_rank_fusion": rrf_metrics,

        "paired_bootstrap": bootstrap_results,
    }

# ---------------------------------------------------------
# PIPELINE
# ---------------------------------------------------------

def run_reranker() -> dict:
    """Train on validation and evaluate once on the held-out test set."""

    if not VALIDATION_FILE.exists():
        raise FileNotFoundError(VALIDATION_FILE)

    if not TEST_FILE.exists():
        raise FileNotFoundError(TEST_FILE)

    RANKING_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("Loading candidate feature datasets...")

    validation = pd.read_parquet(
        VALIDATION_FILE
    )

    test = pd.read_parquet(
        TEST_FILE
    )

    # Confirm that the feature datasets contain one target
    # and one row per candidate within each user sequence.
    for name, frame in (
        ("validation", validation),
        ("test", test),
    ):
        if frame.duplicated(
            GROUP_COLUMNS + [CANDIDATE_COLUMN]
        ).any():
            raise ValueError(
                f"Duplicate candidate keys found in {name}."
            )

        if not frame.groupby(GROUP_COLUMNS)[TARGET_COLUMN].nunique().eq(1).all():
            raise ValueError(
                f"Inconsistent targets found in {name}."
            )

    print("\nTraining reranker...")
    
    model, means, stds = train_reranker(
        validation
    )

    # Load training product frequencies for cold-start
    # and long-tail evaluation.
    train_sequences = pd.read_parquet(
        SPLIT_DIR / "train.parquet"
    )

    popularity = Counter()

    for products in train_sequences["product_ids"]:
        popularity.update(
            product
            for product in products
            if product is not None
        )

    catalog = set(popularity.keys())

    print("\nEvaluating held-out test set...")

    test_metrics = evaluate_model(
        frame=test,
        model=model,
        means=means,
        stds=stds,
        catalog=catalog,
        popularity=popularity,
    )

    # Save model and the exact preprocessing statistics.
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "feature_columns": FEATURE_COLUMNS,
            "feature_means": means.tolist(),
            "feature_stds": stds.tolist(),
            "epochs": EPOCHS,
            "seed": SEED,
            "training_split": "validation",
            "evaluation_split": "test",
        },
        MODEL_FILE,
    )

    results = {
        "model": "PyTorch logistic candidate reranker",
        "training_split": "validation",
        "evaluation_split": "test",
        "test_used_for_training": False,
        "feature_count": len(FEATURE_COLUMNS),
        "training_rows": len(validation),
        "test_rows": len(test),
        "test_metrics": test_metrics,
    }

    METRICS_FILE.write_text(
        json.dumps(
            results,
            indent=4,
        ),
        encoding="utf-8",
    )

    print("\nRERANKER RESULTS")
    print("----------------")

    print(
        json.dumps(
            test_metrics,
            indent=4,
        )
    )

    print("\nArtifacts:")
    print("Model:", MODEL_FILE)
    print("Metrics:", METRICS_FILE)

    return results


if __name__ == "__main__":
    run_reranker()