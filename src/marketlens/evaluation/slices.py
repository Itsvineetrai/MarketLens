"""Cold-start, long-tail and activity-segment evaluation."""
"""Segment-based evaluation utilities."""


from collections import Counter

from marketlens.evaluation.metrics import evaluate_ranking


DEFAULT_K_VALUES = (5, 10, 20)
DEFAULT_LONG_TAIL_THRESHOLD = 5


def evaluate_slices(
    recommendations: list[list],
    targets: list,
    catalog: set,
    popularity: Counter,
    k_values: tuple = DEFAULT_K_VALUES,
    long_tail_threshold: int = DEFAULT_LONG_TAIL_THRESHOLD,
) -> dict:
    """Evaluate recommendations across warm, cold-start and popularity slices."""

    if len(recommendations) != len(targets):
        raise ValueError(
            "Recommendations and targets must have equal lengths."
        )

    if long_tail_threshold < 1:
        raise ValueError("Long-tail threshold must be positive.")

    warm_indices = []
    cold_indices = []
    long_tail_indices = []
    head_indices = []

    valid_indices = []

    for index, target in enumerate(targets):

        if target is None:
            continue

        valid_indices.append(index)

        if target not in catalog:
            cold_indices.append(index)
            continue

        warm_indices.append(index)

        frequency = popularity.get(target, 0)

        if frequency <= long_tail_threshold:
            long_tail_indices.append(index)
        else:
            head_indices.append(index)

    def calculate(indices: list[int]) -> dict:

        if not indices:
            return {"evaluated_targets": 0}

        return evaluate_ranking(
            recommendations=[
                recommendations[i] for i in indices
            ],
            targets=[
                targets[i] for i in indices
            ],
            catalog=catalog,
            k_values=k_values,
        )

    return {
        "overall": calculate(valid_indices),
        "warm_targets": calculate(warm_indices),
        "cold_start_targets": calculate(cold_indices),
        "long_tail_targets": calculate(long_tail_indices),
        "head_targets": calculate(head_indices),
        "long_tail_definition": {
            "frequency_column": "training_product_interactions",
            "maximum_interactions": long_tail_threshold,
            "minimum_interactions": 1,
        },
    }