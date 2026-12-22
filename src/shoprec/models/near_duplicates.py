"""Near-duplicate filter of the shopping mode: drop products too close to an item of the basket.

A candidate is a near duplicate of the basket when it shares its product category with a basket
item and their fused text+image vectors have a cosine >= threshold. The same class is used by the
API and by the offline evaluation that chooses the threshold (scripts/evaluate_near_duplicates.py).
"""

from collections.abc import Iterable

from typing import Any

import numpy as np

NO_FILTER = "off"


class NearDuplicateFilter:
    """Remove near duplicates of the basket from ranked lists, then complete with a fallback."""

    def __init__(
        self,
        vectors: np.ndarray,
        row: dict[str, int],
        categories: dict[str, str],
        threshold: float,
        ignored_categories: Iterable[str] = (),
    ) -> None:
        """Keep the L2-normalised item vectors, their categories and the cosine threshold."""
        self.vectors = vectors
        self.row = row
        self.categories = categories
        self.threshold = threshold
        self.ignored = set(ignored_categories)

    def with_threshold(self, threshold: float) -> "NearDuplicateFilter":
        """Same filter with another threshold (shares the vectors, for threshold searches)."""
        return NearDuplicateFilter(self.vectors, self.row, self.categories, threshold, self.ignored)

    def _category(self, item_id: str) -> str | None:
        """Category used for matching (None when unknown or ignored, e.g. the "Other" bucket)."""
        category = self.categories.get(item_id)
        if category is None or category in self.ignored or item_id not in self.row:
            return None
        return category

    def basket_groups(self, basket: list[str]) -> dict[str, np.ndarray]:
        """Vectors of the basket items, grouped by category."""
        rows: dict[str, list[int]] = {}
        for item_id in basket:
            category = self._category(item_id)
            if category is not None:
                rows.setdefault(category, []).append(self.row[item_id])
        groups: dict[str, np.ndarray] = {}
        for category, indices in rows.items():
            groups[category] = self.vectors[indices]
        return groups

    def is_near_duplicate(self, item_id: str, groups: dict[str, np.ndarray]) -> bool:
        """True when the item is too similar to a basket item of the same category."""
        category = self._category(item_id)
        if category is None or category not in groups:
            return False
        similarity = groups[category] @ self.vectors[self.row[item_id]]
        return float(similarity.max()) >= self.threshold

    def select(
        self, basket: list[str], ranked: list[str], fallback: Iterable[str], k: int
    ) -> list[str]:
        """First k items of `ranked` then `fallback` not in the basket and not near duplicates."""
        groups = self.basket_groups(basket)
        seen = set(basket)
        selected: list[str] = []
        for source in (ranked, fallback):
            for item_id in source:
                if len(selected) == k:
                    return selected
                if item_id in seen:
                    continue
                seen.add(item_id)
                if not self.is_near_duplicate(item_id, groups):
                    selected.append(item_id)
        return selected


def relative_ndcg(rows: list[dict], blocks: list[str], threshold: Any, k: int) -> float:
    """Mean over `blocks` of nDCG@k with the threshold divided by nDCG@k without filter."""
    ratios: list[float] = []
    for block in blocks:
        reference = 0.0
        value = 0.0
        for row in rows:
            if row["block"] == block and row["threshold"] == NO_FILTER:
                reference = row[f"ndcg@{k}"]
            if row["block"] == block and row["threshold"] == threshold:
                value = row[f"ndcg@{k}"]
        ratios.append(value / reference if reference > 0 else 1.0)
    return sum(ratios) / len(ratios)


def choose_threshold(rows: list[dict], shopping: dict[str, Any], k: int) -> float:
    """Lowest threshold whose mean relative nDCG loss stays within the tolerance (else highest)."""
    tolerance = shopping["max_relative_ndcg_loss"]
    for threshold in sorted(shopping["threshold_grid"]):
        if relative_ndcg(rows, shopping["selection_blocks"], threshold, k) >= 1 - tolerance:
            return threshold
    return max(shopping["threshold_grid"])
