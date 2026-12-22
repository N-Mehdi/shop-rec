"""Content-based "Similar products" from text + image embeddings, with an accent on new items."""

import math

import numpy as np

from collections.abc import Callable

from shoprec.data.split import EvalUser
from shoprec.models.base import fill_with, top_k_excluding


class ExactIndex:
    """Brute-force cosine search over L2-normalised vectors (reference for the Qdrant index)."""

    def __init__(self, item_ids: list[str], vectors: np.ndarray) -> None:
        """Keep the vectors and the id <-> row mapping."""
        self.item_ids = item_ids
        self.vectors = vectors.astype(np.float32)
        self.row: dict[str, int] = {}
        for index, item_id in enumerate(item_ids):
            self.row[item_id] = index

    def subset(self, keep: set[str]) -> "ExactIndex":
        """Index restricted to the items of `keep` (e.g. new products)."""
        ids: list[str] = []
        rows: list[int] = []
        for item_id, row in self.row.items():
            if item_id in keep:
                ids.append(item_id)
                rows.append(row)
        return ExactIndex(ids, self.vectors[rows])

    def search(
        self, queries: np.ndarray, query_ids: list[str], top_n: int, chunk: int = 1024
    ) -> list[list[tuple[str, float]]]:
        """Top_n neighbours of each query vector, never returning the query item itself."""
        results: list[list[tuple[str, float]]] = []
        take = min(top_n + 1, len(self.item_ids))
        for start in range(0, len(queries), chunk):
            scores = queries[start : start + chunk] @ self.vectors.T
            if take < scores.shape[1]:
                top = np.argpartition(-scores, take - 1, axis=1)[:, :take]
            else:
                top = np.tile(np.arange(scores.shape[1]), (scores.shape[0], 1))
            for offset in range(len(top)):
                query_id = query_ids[start + offset]
                order = top[offset][np.argsort(-scores[offset, top[offset]], kind="stable")]
                neighbours: list[tuple[str, float]] = []
                for column in order:
                    if self.item_ids[column] != query_id and len(neighbours) < top_n:
                        neighbours.append((self.item_ids[column], float(scores[offset, column])))
                results.append(neighbours)
        return results

    def vectors_of(self, item_ids: list[str]) -> np.ndarray:
        """Stack the vectors of known items."""
        rows: list[int] = []
        for item_id in item_ids:
            rows.append(self.row[item_id])
        return self.vectors[rows]

    def similar(self, item_id: str, top_n: int) -> list[tuple[str, float]]:
        """Neighbours of one item, empty if the item has no embedding."""
        if item_id not in self.row:
            return []
        return self.search(self.vectors_of([item_id]), [item_id], top_n)[0]


class SimilarItemsRecommender:
    """Rank items by similarity to the user's last purchases, with extra slots for new items.

    Each recent history item retrieves its nearest products in the whole catalog and, when
    `new_candidates_per_query` > 0, its nearest products among new items only (the Qdrant
    `is_new` filter). New items also receive an additive score boost.
    """

    def __init__(
        self,
        index: ExactIndex,
        history_items: int,
        candidates_per_query: int,
        recency_decay: float,
        new_items: set[str],
        new_item_boost: float,
        new_candidates_per_query: int,
        fallback: list[str],
    ) -> None:
        """Store the index, the cold-item set and the scoring hyperparameters."""
        self.index = index
        self.new_index = index.subset(new_items) if new_candidates_per_query > 0 else None
        self.history_items = history_items
        self.candidates_per_query = candidates_per_query
        self.recency_decay = recency_decay
        self.new_items = new_items
        self.new_item_boost = new_item_boost
        self.new_candidates_per_query = new_candidates_per_query
        self.fallback = fallback
        self.cache: dict[str, list[tuple[str, float]]] = {}
        self.neighbour_fn: Callable[[str], list[tuple[str, float]]] | None = None

    def _search(self, items: list[str]) -> list[list[tuple[str, float]]]:
        """Neighbours in the full catalog, merged with neighbours among new items."""
        queries = self.index.vectors_of(items)
        found = self.index.search(queries, items, self.candidates_per_query)
        if self.new_index is None or not self.new_index.item_ids:
            return found
        new_found = self.new_index.search(queries, items, self.new_candidates_per_query)
        merged: list[list[tuple[str, float]]] = []
        for general, cold in zip(found, new_found, strict=True):
            merged.append(general + cold)
        return merged

    def precompute(self, users: list[EvalUser]) -> "SimilarItemsRecommender":
        """Search the neighbours of every recent history item in one batched pass."""
        wanted: list[str] = []
        for user in users:
            for item in user.history[-self.history_items :]:
                if item in self.index.row and item not in self.cache:
                    self.cache[item] = []
                    wanted.append(item)
        for item, found in zip(wanted, self._search(wanted), strict=True):
            self.cache[item] = found
        return self

    def neighbours(self, item_id: str) -> list[tuple[str, float]]:
        """Neighbours of one item, computed on demand when not cached."""
        if self.neighbour_fn is not None:
            return self.neighbour_fn(item_id)
        if item_id not in self.cache:
            if item_id not in self.index.row:
                return []
            self.cache[item_id] = self._search([item_id])[0]
        return self.cache[item_id]

    def score_history(self, history: list[str]) -> dict[str, float]:
        """Max over recent history items of recency-weighted similarity, plus the new-item boost."""
        scores: dict[str, float] = {}
        recent = history[-self.history_items :]
        for position, item in enumerate(reversed(recent)):
            weight = math.pow(self.recency_decay, position)
            for neighbour, similarity in self.neighbours(item):
                value = weight * similarity
                if neighbour in self.new_items:
                    value += self.new_item_boost
                if value > scores.get(neighbour, -math.inf):
                    scores[neighbour] = value
        return scores

    def recommend_with_scores(self, user: EvalUser, k: int) -> tuple[list[str], dict[str, float]]:
        """Top-k items (fallback-completed) and the similarity scores they were ranked by."""
        scores = self.score_history(user.history)
        ranked = sorted(scores, key=lambda item: (-scores[item], item))
        exclude = set(user.history)
        primary = top_k_excluding(ranked, exclude, k)
        return fill_with(primary, self.fallback, exclude, k), scores

    def recommend(self, user: EvalUser, k: int) -> list[str]:
        """Most similar items to the recent history, completed with the fallback ranking."""
        return self.recommend_with_scores(user, k)[0]
