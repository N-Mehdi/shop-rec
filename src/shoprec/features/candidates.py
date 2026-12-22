"""Candidate generation from every source and point-in-time features for the reranker."""

import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import polars as pl

from shoprec.data.split import EvalUser
from shoprec.models.cooccurrence import CooccurrenceRecommender
from shoprec.models.embeddings import ItemEmbeddings
from shoprec.models.popularity import PopularityRecommender
from shoprec.models.sasrec import SasrecRecommender
from shoprec.models.similar import SimilarItemsRecommender

FEATURES = [
    "pop_recent",
    "pop_all",
    "item_age_days",
    "item_last_sale_days",
    "user_history_len",
    "user_last_purchase_days",
    "cooc_score",
    "cooc_rank",
    "sim_fused",
    "sim_text",
    "sim_image",
    "sim_rank",
    "sasrec_score",
    "sasrec_rank",
    "pop_rank",
    "same_store_share",
    "n_sources",
]


@dataclass
class Sources:
    """Candidate generators fitted on interactions strictly before `cutoff`."""

    cutoff: datetime
    popularity: PopularityRecommender
    popularity_all: PopularityRecommender
    cooccurrence: CooccurrenceRecommender
    similar: SimilarItemsRecommender
    sasrec: SasrecRecommender | None
    embeddings: ItemEmbeddings
    item_first_sale: dict[str, datetime]
    item_last_sale: dict[str, datetime]
    item_store: dict[str, str]


def item_sale_dates(
    train: pl.DataFrame, cutoff: datetime
) -> tuple[dict[str, datetime], dict[str, datetime]]:
    """First and last sale date of every item before the cutoff."""
    dates = (
        train.filter(pl.col("timestamp") < cutoff)
        .group_by("item_id")
        .agg(pl.col("timestamp").min().alias("first"), pl.col("timestamp").max().alias("last"))
    )
    first: dict[str, datetime] = {}
    last: dict[str, datetime] = {}
    for item_id, first_sale, last_sale in dates.iter_rows():
        first[item_id] = first_sale
        last[item_id] = last_sale
    return first, last


def item_stores(items: pl.DataFrame) -> dict[str, str]:
    """Store (brand) of each item, empty when unknown."""
    stores: dict[str, str] = {}
    for item_id, store in items.select("item_id", "store").iter_rows():
        stores[item_id] = store or ""
    return stores


def _ranked(scores: dict[str, float], exclude: set[str], limit: int) -> list[str]:
    """Best `limit` items of a score dictionary, excluding the history."""
    ordered = sorted(scores, key=lambda item: (-scores[item], item))
    selected: list[str] = []
    for item in ordered:
        if item not in exclude:
            selected.append(item)
            if len(selected) == limit:
                break
    return selected


def _days(later: datetime, earlier: datetime | None) -> float:
    """Days between two dates, NaN when the earlier one is unknown."""
    if earlier is None:
        return math.nan
    return (later - earlier).total_seconds() / 86400.0


def _max_similarity(matrix: np.ndarray, rows: list[int], history_rows: list[int]) -> np.ndarray:
    """Max cosine between each candidate row and the history rows (NaN when unavailable)."""
    result = np.full(len(rows), np.nan, dtype=np.float32)
    if not history_rows:
        return result
    known: list[int] = []
    positions: list[int] = []
    for position, row in enumerate(rows):
        if row >= 0:
            known.append(row)
            positions.append(position)
    if known:
        sims = matrix[known] @ matrix[history_rows].T
        result[positions] = sims.max(axis=1)
    return result


class CandidateBuilder:
    """Turn a user's history into a candidate table with one feature row per (user, item)."""

    def __init__(self, sources: Sources, per_source: int, history_items: int) -> None:
        """Keep the fitted sources and precompute fused vectors."""
        self.sources = sources
        self.per_source = per_source
        self.history_items = history_items
        self.fused = sources.similar.index.vectors
        self.row = sources.similar.index.row

    def source_lists(
        self, user: EvalUser, sasrec_scores: np.ndarray | None
    ) -> dict[str, list[str]]:
        """Top candidates of each source for the user."""
        exclude = set(user.history)
        lists: dict[str, list[str]] = {}
        popular: list[str] = []
        for item in self.sources.popularity.ranking:
            if item not in exclude:
                popular.append(item)
            if len(popular) == self.per_source:
                break
        lists["pop"] = popular
        lists["cooc"] = _ranked(
            self.sources.cooccurrence.score_history(user.history), exclude, self.per_source
        )
        lists["sim"] = _ranked(
            self.sources.similar.score_history(user.history), exclude, self.per_source
        )
        lists["sasrec"] = []
        if sasrec_scores is not None and np.isfinite(sasrec_scores).any():
            vocab_items = self.sources.sasrec.vocab.items
            take = min(self.per_source + len(exclude), len(sasrec_scores) - 1)
            top = np.argpartition(-sasrec_scores, take)[: take + 1]
            order = top[np.argsort(-sasrec_scores[top], kind="stable")]
            for position in order:
                if vocab_items[position] not in exclude and len(lists["sasrec"]) < self.per_source:
                    lists["sasrec"].append(vocab_items[position])
        return lists

    def user_rows(self, user: EvalUser, sasrec_scores: np.ndarray | None) -> dict[str, list[Any]]:
        """Candidate items and their features for one user (columns as lists)."""
        lists = self.source_lists(user, sasrec_scores)
        candidates: list[str] = []
        seen: set[str] = set()
        ranks: dict[str, dict[str, int]] = {}
        for source, items in lists.items():
            ranks[source] = {}
            for rank, item in enumerate(items):
                ranks[source][item] = rank + 1
                if item not in seen:
                    seen.add(item)
                    candidates.append(item)
        return self._features(user, candidates, ranks, sasrec_scores)

    def _features(
        self,
        user: EvalUser,
        candidates: list[str],
        ranks: dict[str, dict[str, int]],
        sasrec_scores: np.ndarray | None,
    ) -> dict[str, list[Any]]:
        """Compute the feature columns of one user's candidates."""
        src = self.sources
        cutoff = src.cutoff
        recent = user.history[-self.history_items :]
        history_rows: list[int] = []
        for item in recent:
            if item in self.row:
                history_rows.append(self.row[item])
        rows: list[int] = []
        for item in candidates:
            rows.append(self.row.get(item, -1))
        sim_fused = _max_similarity(self.fused, rows, history_rows)
        sim_text = _max_similarity(src.embeddings.text, rows, history_rows)
        sim_image = _max_similarity(src.embeddings.image, rows, history_rows)
        cooc_scores = src.cooccurrence.score_history(user.history)
        history_stores: list[str] = []
        for item in user.history:
            history_stores.append(src.item_store.get(item, ""))
        last_purchase = user.history_times[-1] if user.history_times else None
        columns: dict[str, list[Any]] = {"user_id": [], "item_id": []}
        for name in FEATURES:
            columns[name] = []
        for position, item in enumerate(candidates):
            store = src.item_store.get(item, "")
            same_store = 0
            for history_store in history_stores:
                if store and history_store == store:
                    same_store += 1
            sasrec_value = math.nan
            if sasrec_scores is not None and item in src.sasrec.vocab.index:
                sasrec_value = float(sasrec_scores[src.sasrec.vocab.index[item] - 1])
            n_sources = 0
            for source in ("pop", "cooc", "sim", "sasrec"):
                if item in ranks[source]:
                    n_sources += 1
            columns["user_id"].append(user.user_id)
            columns["item_id"].append(item)
            columns["pop_recent"].append(float(src.popularity.counts.get(item, 0)))
            columns["pop_all"].append(float(src.popularity_all.counts.get(item, 0)))
            columns["item_age_days"].append(_days(cutoff, src.item_first_sale.get(item)))
            columns["item_last_sale_days"].append(_days(cutoff, src.item_last_sale.get(item)))
            columns["user_history_len"].append(float(len(user.history)))
            columns["user_last_purchase_days"].append(_days(cutoff, last_purchase))
            columns["cooc_score"].append(cooc_scores.get(item, 0.0))
            columns["cooc_rank"].append(float(ranks["cooc"].get(item, math.nan)))
            columns["sim_fused"].append(float(sim_fused[position]))
            columns["sim_text"].append(float(sim_text[position]))
            columns["sim_image"].append(float(sim_image[position]))
            columns["sim_rank"].append(float(ranks["sim"].get(item, math.nan)))
            columns["sasrec_score"].append(
                sasrec_value if math.isfinite(sasrec_value) else math.nan
            )
            columns["sasrec_rank"].append(float(ranks["sasrec"].get(item, math.nan)))
            columns["pop_rank"].append(float(ranks["pop"].get(item, math.nan)))
            columns["same_store_share"].append(same_store / max(len(history_stores), 1))
            columns["n_sources"].append(float(n_sources))
        return columns

    def build(self, users: list[EvalUser], with_labels: bool) -> pl.DataFrame:
        """Candidate table for all users; `label` = 1 when the item is a target of the user."""
        frames: list[pl.DataFrame] = []
        for start in range(0, len(users), 256):
            chunk = users[start : start + 256]
            scores = self._sasrec_scores(chunk)
            for offset, user in enumerate(chunk):
                user_scores = None if scores is None else scores[offset]
                frame = pl.DataFrame(self.user_rows(user, user_scores))
                if with_labels:
                    labels: list[int] = []
                    for item in frame["item_id"].to_list():
                        labels.append(int(item in user.targets))
                    frame = frame.with_columns(pl.Series("label", labels, dtype=pl.Int32))
                frames.append(frame)
        return pl.concat(frames, how="vertical")

    def _sasrec_scores(self, users: list[EvalUser]) -> np.ndarray | None:
        """SASRec scores of every vocabulary item for a batch of users."""
        if self.sources.sasrec is None:
            return None
        histories: list[list[str]] = []
        for user in users:
            histories.append(user.history)
        return self.sources.sasrec.user_scores(histories)


def window_start(cutoff: datetime, days: int) -> datetime:
    """Start of the window of `days` days that ends at `cutoff`."""
    return cutoff - timedelta(days=days)
