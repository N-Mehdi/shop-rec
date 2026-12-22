"""Ranking metrics with binary relevance: Recall@K, nDCG@K and catalog coverage."""

import math
from collections.abc import Iterable


def recall_at_k(recommended: list[str], relevant: set[str], k: int) -> float:
    """Share of relevant items found in the top-k recommendations."""
    if not relevant:
        raise ValueError("recall is undefined without relevant items")
    hits = 0
    for item in recommended[:k]:
        if item in relevant:
            hits += 1
    return hits / len(relevant)


def dcg_at_k(recommended: list[str], relevant: set[str], k: int) -> float:
    """Discounted cumulative gain of the top-k list."""
    score = 0.0
    for rank, item in enumerate(recommended[:k]):
        if item in relevant:
            score += 1.0 / math.log2(rank + 2)
    return score


def ndcg_at_k(recommended: list[str], relevant: set[str], k: int) -> float:
    """DCG normalised by the DCG of a perfect ranking of min(|relevant|, k) hits."""
    if not relevant:
        raise ValueError("nDCG is undefined without relevant items")
    ideal = 0.0
    for rank in range(min(len(relevant), k)):
        ideal += 1.0 / math.log2(rank + 2)
    return dcg_at_k(recommended, relevant, k) / ideal


def catalog_coverage(recommendation_lists: Iterable[list[str]], catalog_size: int, k: int) -> float:
    """Share of the catalog that appears in at least one top-k list."""
    if catalog_size <= 0:
        raise ValueError("catalog_size must be positive")
    seen: set[str] = set()
    for recommended in recommendation_lists:
        seen.update(recommended[:k])
    return len(seen) / catalog_size
