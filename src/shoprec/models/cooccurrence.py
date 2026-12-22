"""Item-to-item co-occurrence ("Frequently bought together") from user histories."""

import math
from datetime import datetime, timedelta

import polars as pl

from shoprec.data.split import EvalUser
from shoprec.models.base import fill_with, top_k_excluding


def count_pairs(
    train: pl.DataFrame, cutoff: datetime, max_items: int, window_days: int
) -> pl.DataFrame:
    """Count ordered item pairs bought by the same user within `window_days` of each other."""
    events = (
        train.filter(pl.col("timestamp") < cutoff)
        .sort(["user_id", "timestamp"])
        .group_by("user_id", maintain_order=True)
        .tail(max_items)
        .select("user_id", "item_id", "timestamp")
    )
    multi = events.group_by("user_id").len().filter(pl.col("len") >= 2).select("user_id")
    events = events.join(multi, on="user_id", how="semi")
    pairs = events.join(events, on="user_id", suffix="_b").filter(
        (pl.col("item_id") != pl.col("item_id_b"))
        & ((pl.col("timestamp") - pl.col("timestamp_b")).abs() <= timedelta(days=window_days))
    )
    return pairs.group_by(["item_id", "item_id_b"]).len("count")


class CooccurrenceRecommender:
    """Score items by their co-occurrence with the user's recent purchases."""

    def __init__(
        self,
        max_items: int,
        window_days: int,
        normalization: str,
        recency_decay: float,
        neighbors: int,
        fallback: list[str],
        min_count: int = 1,
    ) -> None:
        """Store hyperparameters; `fallback` fills lists when neighbours run out."""
        self.max_items = max_items
        self.window_days = window_days
        self.normalization = normalization
        self.recency_decay = recency_decay
        self.neighbors = neighbors
        self.fallback = fallback
        self.min_count = min_count
        self.table: dict[str, list[tuple[str, float]]] = {}
        self.pairs = pl.DataFrame()

    def _score_pairs(self, pairs: pl.DataFrame, item_counts: pl.DataFrame) -> pl.DataFrame:
        """Turn raw pair counts into similarity scores."""
        joined = pairs.join(item_counts, on="item_id").join(
            item_counts.rename({"item_id": "item_id_b", "n": "n_b"}), on="item_id_b"
        )
        if self.normalization == "count":
            return joined.with_columns(pl.col("count").cast(pl.Float64).alias("score"))
        if self.normalization == "cosine":
            return joined.with_columns((pl.col("count") / (pl.col("n") * pl.col("n_b")).sqrt()).alias("score"))
        raise ValueError(f"unknown normalization {self.normalization}")

    def fit(self, train: pl.DataFrame, cutoff: datetime) -> "CooccurrenceRecommender":
        """Build the top-neighbour table of every item from interactions before the cutoff."""
        past = train.filter(pl.col("timestamp") < cutoff)
        pairs = count_pairs(past, cutoff, self.max_items, self.window_days)
        pairs = pairs.filter(pl.col("count") >= self.min_count)
        item_counts = past.group_by("item_id").len("n")
        scored = self._score_pairs(pairs, item_counts)
        ranked = (
            scored.sort(["item_id", "score", "count", "item_id_b"], descending=[False, True, True, False])
            .group_by("item_id", maintain_order=True)
            .head(self.neighbors)
        )
        self.pairs = ranked.select("item_id", "item_id_b", "count", "score")
        self.table = {}
        for item_a, item_b, score in ranked.select("item_id", "item_id_b", "score").iter_rows():
            self.table.setdefault(item_a, []).append((item_b, score))
        return self

    def similar_items(self, item_id: str, k: int) -> list[tuple[str, float]]:
        """Return the k items most often bought with `item_id`."""
        return self.table.get(item_id, [])[:k]

    def score_history(self, history: list[str]) -> dict[str, float]:
        """Sum neighbour scores of the history items, weighting recent items more."""
        scores: dict[str, float] = {}
        recent = history[-self.max_items :]
        for position, item in enumerate(reversed(recent)):
            weight = math.pow(self.recency_decay, position)
            for neighbour, score in self.table.get(item, []):
                scores[neighbour] = scores.get(neighbour, 0.0) + weight * score
        return scores

    def recommend(self, user: EvalUser, k: int) -> list[str]:
        """Rank co-occurring items, then complete with the fallback ranking."""
        scores = self.score_history(user.history)
        ranked = sorted(scores, key=lambda item: (-scores[item], item))
        exclude = set(user.history)
        primary = top_k_excluding(ranked, exclude, k)
        return fill_with(primary, self.fallback, exclude, k)
