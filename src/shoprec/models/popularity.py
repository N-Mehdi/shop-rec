"""Popularity baseline: most interacted items, optionally over a recent window."""

from datetime import datetime, timedelta

import polars as pl

from shoprec.data.split import EvalUser
from shoprec.models.base import top_k_excluding


class PopularityRecommender:
    """Rank items by number of interactions before the cutoff."""

    def __init__(self, window_days: int | None = None) -> None:
        """Count all train interactions, or only the last `window_days` before the cutoff."""
        self.window_days = window_days
        self.ranking: list[str] = []
        self.counts: dict[str, int] = {}

    def fit(self, train: pl.DataFrame, cutoff: datetime) -> "PopularityRecommender":
        """Count interactions per item in the chosen window, ties broken by item id."""
        frame = train.filter(pl.col("timestamp") < cutoff)
        if self.window_days is not None:
            frame = frame.filter(pl.col("timestamp") >= cutoff - timedelta(days=self.window_days))
        counts = frame.group_by("item_id").len().sort(["len", "item_id"], descending=[True, False])
        self.ranking = counts["item_id"].to_list()
        self.counts = {}
        for item_id, count in counts.iter_rows():
            self.counts[item_id] = count
        return self

    def recommend(self, user: EvalUser, k: int) -> list[str]:
        """Return the most popular items not yet bought by the user."""
        return top_k_excluding(self.ranking, set(user.history), k)
