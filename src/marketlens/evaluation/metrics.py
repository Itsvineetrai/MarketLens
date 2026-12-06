from math import log2


def evaluate_ranking(
    recommendations: list[list],
    targets: list,
    catalog: set,
    k_values: tuple = (5, 10, 20),
) -> dict:
    """Evaluate ranked recommendations against next-item targets."""

    if len(recommendations) != len(targets):
        raise ValueError(
            "Recommendations and targets must have equal lengths."
        )

    if not k_values or any(k <= 0 for k in k_values):
        raise ValueError("All k_values must be positive integers.")

    if 20 not in k_values:
        raise ValueError("k_values must include 20 for MRR@20.")

    max_k = max(k_values)

    # Exclude records without a valid target.
    valid_records = [
        (ranked_items[:max_k], target)
        for ranked_items, target in zip(recommendations, targets)
        if target is not None
    ]

    if not valid_records:
        raise ValueError("No valid targets available for evaluation.")

    evaluated = len(valid_records)
    catalog = set(catalog)

    hits = {k: 0 for k in k_values}
    ndcg = {k: 0.0 for k in k_values}

    reciprocal_rank = 0.0
    cold_start = 0
    recommended_items = set()

    for ranked_items, target in valid_records:

        recommended_items.update(ranked_items)

        if target not in catalog:
            cold_start += 1

        rank = next(
            (
                index + 1
                for index, item in enumerate(ranked_items)
                if item == target
            ),
            None,
        )

        if rank is None:
            continue

        if rank <= 20:
            reciprocal_rank += 1 / rank

        for k in k_values:
            if rank <= k:
                hits[k] += 1
                ndcg[k] += 1 / log2(rank + 1)

    results = {
        "evaluated_targets": evaluated,
        "cold_start_targets": cold_start,
        "target_catalog_coverage": (
            (evaluated - cold_start) / evaluated
        ),
        "mrr_at_20": reciprocal_rank / evaluated,
        "catalog_coverage_at_20": (
            len(recommended_items & catalog) / len(catalog)
            if catalog else 0.0
        ),
    }

    for k in k_values:
        results[f"recall_at_{k}"] = hits[k] / evaluated
        results[f"ndcg_at_{k}"] = ndcg[k] / evaluated

    return results