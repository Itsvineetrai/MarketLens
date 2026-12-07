import argparse
from datetime import timedelta

import numpy as np
import pandas as pd
import torch

from marketlens.recommendation.baselines.covisitation import (
    load_sequences,
    train_covisitation,
    train_product_popularity,
)
from marketlens.recommendation.ranking.features import (
    DEVICE,
    SPLIT_DIR,
    build_candidate_features,
    build_product_metadata,
    load_sasrec,
)
from marketlens.recommendation.ranking.reranker import (
    CandidateReranker,
    FEATURE_COLUMNS,
    MODEL_FILE,
    prepare_features,
    rank_candidates,
)
from marketlens.recommendation.retrieval.faiss_index import load_faiss_index

TRAIN_FILE = SPLIT_DIR / "train.parquet"
DEFAULT_TOP_K = 10
SYNTHETIC_TARGET = "__marketlens_inference_target__"


class RecommendationService:
    """Load recommendation artifacts once and serve predictions."""

    def __init__(self) -> None:
        self._load_artifacts()

    def _load_artifacts(self) -> None:
        """Load trained models and retrieval artifacts."""
        for path in (TRAIN_FILE, MODEL_FILE):
            if not path.exists():
                raise FileNotFoundError(f"Required inference artifact missing: {path}")

        self.sasrec, self.product_to_id, self.id_to_product = load_sasrec()

        train_sequences = load_sequences(TRAIN_FILE)
        self.cooccurrence = train_covisitation(train_sequences)
        self.popularity = train_product_popularity(train_sequences)

        self.content_index = load_faiss_index()
        self.product_metadata = build_product_metadata(
            self.popularity,
            self.content_index,
        )

        checkpoint = torch.load(
            MODEL_FILE,
            map_location=DEVICE,
            weights_only=True,
        )

        if checkpoint.get("feature_columns") != FEATURE_COLUMNS:
            raise ValueError("Reranker feature schema does not match inference schema.")

        self.reranker = CandidateReranker(
            input_dim=len(FEATURE_COLUMNS),
        ).to(DEVICE)
        self.reranker.load_state_dict(checkpoint["model_state_dict"])
        self.reranker.eval()

        self.feature_means = np.asarray(
            checkpoint["feature_means"],
            dtype=np.float32,
        )
        self.feature_stds = np.asarray(
            checkpoint["feature_stds"],
            dtype=np.float32,
        )

        expected_shape = (len(FEATURE_COLUMNS),)
        if (
            self.feature_means.shape != expected_shape
            or self.feature_stds.shape != expected_shape
        ):
            raise ValueError(
                "Reranker normalization parameters have invalid dimensions."
            )

        if (
            not np.isfinite(self.feature_means).all()
            or not np.isfinite(self.feature_stds).all()
            or np.any(self.feature_stds <= 0)
        ):
            raise ValueError(
                "Reranker normalization parameters contain invalid values."
            )

        print("Recommendation artifacts loaded successfully.")

    def _validate_and_clean_history(
        self,
        history_product_ids: list[str],
    ) -> list[str]:
        """Validate and normalize history against available recommendation artifacts."""
        if not isinstance(history_product_ids, list) or not history_product_ids:
            raise ValueError("History must be a non-empty list of product IDs.")

        cleaned_history = []
        for product in history_product_ids:
            if not isinstance(product, str) or not product.strip():
                raise ValueError("History must contain non-empty product ID strings.")
            cleaned_history.append(product.strip())

        if SYNTHETIC_TARGET in cleaned_history:
            raise ValueError("History contains a reserved internal product ID.")

        known_products = (
            set(self.product_to_id)
            | set(self.cooccurrence)
            | set(self.content_index.product_to_position)
        )
        unknown_products = set(cleaned_history) - known_products
        if unknown_products:
            raise ValueError(
                f"Unknown product IDs in history: {sorted(unknown_products)[:10]}"
            )

        return cleaned_history

    @staticmethod
    def _build_inference_sequence(
        history_product_ids: list[str],
        prediction_time: pd.Timestamp,
    ) -> dict:
        """Convert request history into the existing sequence format."""
        history_timestamps = [
            prediction_time - timedelta(seconds=len(history_product_ids) - index)
            for index in range(len(history_product_ids))
        ]
        return {
            "user_id": "__inference_user__",
            "sequence_id": "__inference_sequence__",
            "product_ids": history_product_ids + [SYNTHETIC_TARGET],
            "timestamps": history_timestamps + [prediction_time],
        }

    def recommend(
        self,
        history_product_ids: list[str],
        prediction_time: str | pd.Timestamp,
        top_k: int = DEFAULT_TOP_K,
    ) -> list[dict]:
        """Generate and rerank recommendations for one history."""
        cleaned_history = self._validate_and_clean_history(history_product_ids)

        if not isinstance(top_k, int) or isinstance(top_k, bool):
            raise ValueError("top_k must be an integer.")
        if not 1 <= top_k <= 20:
            raise ValueError("top_k must be between 1 and 20.")

        try:
            parsed_time = pd.Timestamp(prediction_time)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Invalid prediction timestamp.") from exc

        if pd.isna(parsed_time):
            raise ValueError("Invalid prediction timestamp.")

        if parsed_time.tz is not None:
            parsed_time = parsed_time.tz_convert(None)

        sequence = self._build_inference_sequence(
            cleaned_history,
            parsed_time,
        )

        frame = build_candidate_features(
            sequences=[sequence],
            model=self.sasrec,
            product_to_id=self.product_to_id,
            id_to_product=self.id_to_product,
            cooccurrence=self.cooccurrence,
            popularity=self.popularity,
            content_index=self.content_index,
            product_metadata=self.product_metadata,
            split_name="inference",
        )

        if frame.empty:
            return []

        features, _, _ = prepare_features(
            frame,
            means=self.feature_means,
            stds=self.feature_stds,
        )

        with torch.no_grad():
            logits = self.reranker(
                torch.tensor(
                    features,
                    dtype=torch.float32,
                    device=DEVICE,
                )
            )
            scores = torch.sigmoid(logits).cpu().numpy()

        recommendations = rank_candidates(frame, scores)
        sequence_key = ("__inference_user__", "__inference_sequence__")
        ranked_products = recommendations.get(sequence_key, [])[:top_k]

        score_by_product = dict(zip(frame["candidate_product_id"], scores))

        return [
            {
                "product_id": product,
                "score": float(score_by_product[product]),
            }
            for product in ranked_products
        ]


def main() -> None:
    """CLI entry point for offline recommendation inference."""
    parser = argparse.ArgumentParser(
        description="MarketLens recommendation inference"
    )
    parser.add_argument(
        "--history",
        nargs="+",
        required=True,
        help="Chronologically ordered historical product IDs.",
    )
    parser.add_argument(
        "--prediction-time",
        required=True,
        help="Prediction timestamp, e.g. 2023-05-29T12:00:00",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help="Number of recommendations (1-20).",
    )
    args = parser.parse_args()

    service = RecommendationService()
    try:
        results = service.recommend(
            history_product_ids=args.history,
            prediction_time=args.prediction_time,
            top_k=args.top_k,
        )
    except ValueError as exc:
        parser.error(str(exc))

    print("\nRECOMMENDATIONS")
    print("----------------")
    if not results:
        print("No candidates generated.")
        return

    for rank, result in enumerate(results, start=1):
        print(f"{rank:02d}. Product: {result['product_id']} | Score: {result['score']:.6f}")


if __name__ == "__main__":
    main()
