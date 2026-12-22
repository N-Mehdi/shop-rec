"""Recommendation service: the three shop blocks and the final reranked list."""

import math
import os
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

import lightgbm as lgb
import polars as pl

from shoprec.data.split import EvalUser
from shoprec.features.candidates import FEATURES, CandidateBuilder, Sources
from shoprec.models.base import fill_with, top_k_excluding
from shoprec.models.near_duplicates import NearDuplicateFilter
from shoprec.models.reranker import rank_candidates
from shoprec.models.similar import SimilarItemsRecommender

NEIGHBOUR_CACHE_SIZE = int(os.environ.get("NEIGHBOUR_CACHE_SIZE", "50000"))
BASKET_USER = "basket"


@dataclass
class Recommendation:
    """One recommended product with its display fields."""

    item_id: str
    title: str
    price: float | None
    image_url: str | None
    score: float | None
    is_new: bool


class RecommenderService:
    """Holds the fitted sources, the reranker and the product catalog."""

    def __init__(
        self,
        sources: Sources,
        items: pl.DataFrame,
        histories: dict[str, list[tuple[str, datetime]]],
        booster: lgb.Booster | None,
        per_source: int,
        history_items: int,
        similar_block: SimilarItemsRecommender | None = None,
        categories: dict[str, str] | None = None,
        name: str = "",
        near_duplicates: NearDuplicateFilter | None = None,
        overfetch: int = 1,
    ) -> None:
        """Index the catalog for display and keep user histories (frozen at the cutoff)."""
        self.name = name
        self.near_duplicates = near_duplicates
        self.overfetch = overfetch
        self.sources = sources
        self.categories = categories or {}
        self.similar_block = similar_block or sources.similar
        self.histories = histories
        self.booster = booster
        self.builder = CandidateBuilder(sources, per_source, history_items)
        self.catalog: dict[str, dict[str, Any]] = {}
        for row in items.select("item_id", "title", "price", "image_url", "store").iter_rows(
            named=True
        ):
            self.catalog[row["item_id"]] = row
        self.known_items = set(sources.popularity.counts)
        self.search_table = search_table(items, sources.popularity.counts)

    def user(self, user_id: str) -> EvalUser:
        """User with their history (empty for unknown users: cold start)."""
        events = self.histories.get(user_id, [])
        items: list[str] = []
        times: list[datetime] = []
        for item_id, timestamp in events:
            items.append(item_id)
            times.append(timestamp)
        return EvalUser(user_id=user_id, history=items, history_times=times, targets=set())

    def describe(self, item_id: str, score: float | None) -> Recommendation:
        """Attach catalog fields to an item id."""
        row = self.catalog.get(item_id, {})
        price = row.get("price")
        return Recommendation(
            item_id=item_id,
            title=row.get("title") or item_id,
            price=None
            if price is None or (isinstance(price, float) and math.isnan(price))
            else price,
            image_url=row.get("image_url"),
            score=score,
            is_new=item_id not in self.known_items,
        )

    def _describe_all(self, scored: list[tuple[str, float | None]]) -> list[Recommendation]:
        """Describe a list of (item, score) pairs."""
        described: list[Recommendation] = []
        for item_id, score in scored:
            described.append(self.describe(item_id, score))
        return described

    def history(self, user_id: str) -> list[dict[str, Any]]:
        """Purchases of the user before the cutoff, oldest first."""
        rows: list[dict[str, Any]] = []
        for item_id, timestamp in self.histories.get(user_id, []):
            entry = self.describe(item_id, None).__dict__
            entry["date"] = timestamp.date().isoformat()
            rows.append(entry)
        return rows

    def popular(self, exclude: set[str], k: int) -> list[Recommendation]:
        """Most popular products of the recent window."""
        items = top_k_excluding(self.sources.popularity.ranking, exclude, k)
        scored: list[tuple[str, float | None]] = []
        for item in items:
            scored.append((item, float(self.sources.popularity.counts.get(item, 0))))
        return self._describe_all(scored)

    def for_you(self, user_id: str, k: int) -> list[Recommendation]:
        """Block 1 for a known customer (see `for_you_of`)."""
        return self.for_you_of(self.user(user_id), k)

    def for_you_of(self, user: EvalUser, k: int) -> list[Recommendation]:
        """Block 1, "Recommended for you": SASRec on the sequence (popularity fallback)."""
        sasrec = self.sources.sasrec
        if sasrec is None or not user.history:
            return self.popular(set(user.history), k)
        items = sasrec.recommend(user, k)
        scores = sasrec.score_items(user.history, items)
        scored: list[tuple[str, float | None]] = []
        for item, score in zip(items, scores, strict=True):
            scored.append((item, None if math.isnan(score) else score))
        return self._describe_all(scored)

    def bought_together_item(self, item_id: str, k: int) -> list[Recommendation]:
        """Neighbours of one product in "Frequently bought together"."""
        return self._describe_all(self.sources.cooccurrence.similar_items(item_id, k))

    def bought_together(self, user_id: str, k: int) -> list[Recommendation]:
        """Block 2 for a known customer (see `bought_together_of`)."""
        return self.bought_together_of(self.user(user_id), k)

    def bought_together_of(self, user: EvalUser, k: int) -> list[Recommendation]:
        """Block 2: co-purchases of the recent items, completed with popular products."""
        scores = self.sources.cooccurrence.score_history(user.history)
        exclude = set(user.history)
        ranked = sorted(scores, key=lambda item: (-scores[item], item))
        primary = top_k_excluding(ranked, exclude, k)
        items = fill_with(primary, self.sources.popularity.ranking, exclude, k)
        scored: list[tuple[str, float | None]] = []
        for item in items:
            scored.append((item, scores.get(item)))
        return self._describe_all(scored)

    def similar_item(self, item_id: str, k: int) -> list[Recommendation]:
        """Products closest to one product in the fused text+image space."""
        return self._describe_all(self.sources.similar.neighbours(item_id)[:k])

    def similar(self, user_id: str, k: int) -> list[Recommendation]:
        """Block 3 for a known customer (see `similar_of`)."""
        return self.similar_of(self.user(user_id), k)

    def similar_of(self, user: EvalUser, k: int) -> list[Recommendation]:
        """Block 3: products similar to the last purchases, with new products promoted."""
        if not user.history:
            return self.popular(set(), k)
        items, scores = self.similar_block.recommend_with_scores(user, k)
        scored: list[tuple[str, float | None]] = []
        for item in items:
            scored.append((item, scores.get(item)))
        return self._describe_all(scored)

    def final(self, user_id: str, k: int) -> list[Recommendation]:
        """Final list for a known customer (see `final_of`)."""
        return self.final_of(self.user(user_id), k)

    def final_of(self, user: EvalUser, k: int) -> list[Recommendation]:
        """Final list: candidates of every source reranked by LightGBM."""
        if not user.history:
            return self.popular(set(), k)
        if self.booster is None:
            return self.similar_of(user, k)
        sasrec_scores = None
        if self.sources.sasrec is not None:
            sasrec_scores = self.sources.sasrec.user_scores([user.history])[0]
        frame = pl.DataFrame(self.builder.user_rows(user, sasrec_scores))
        if frame.height == 0:
            return self.popular(set(user.history), k)
        ranked = rank_candidates(self.booster, frame, FEATURES, k)[user.user_id]
        return self._describe_all(self._final_scores(frame, ranked))

    def basket_user(self, items: list[str]) -> EvalUser:
        """A basket as a customer history, every item dated the cutoff (the shop's "today")."""
        history: list[str] = []
        times: list[datetime] = []
        for item_id in items:
            if item_id not in history:
                history.append(item_id)
                times.append(self.sources.cutoff)
        return EvalUser(user_id=BASKET_USER, history=history, history_times=times, targets=set())

    def unknown_items(self, items: list[str]) -> list[str]:
        """Ids of a list that are not in the catalog, in input order."""
        unknown: list[str] = []
        for item_id in items:
            if item_id not in self.catalog and item_id not in unknown:
                unknown.append(item_id)
        return unknown

    def basket_blocks(self) -> dict[str, Callable[[EvalUser, int], list[Recommendation]]]:
        """Blocks of the shopping mode in display order (same code as for customers)."""
        return {
            "for-you": self.for_you_of,
            "bought-together": self.bought_together_of,
            "final": self.final_of,
        }

    def basket(self, items: list[str], k: int) -> dict[str, list[Recommendation]]:
        """The basket blocks, in display order, without near duplicates of the basket items."""
        user = self.basket_user(items)
        depth = k * self.overfetch if self.near_duplicates is not None else k
        blocks: dict[str, list[Recommendation]] = {}
        for name, block in self.basket_blocks().items():
            blocks[name] = self.without_near_duplicates(user, block(user, depth), k)
        return blocks

    def without_near_duplicates(
        self, user: EvalUser, ranked: list[Recommendation], k: int
    ) -> list[Recommendation]:
        """Top k of a ranked list after the near-duplicate filter, completed by popularity."""
        if self.near_duplicates is None:
            return ranked[:k]
        by_item: dict[str, Recommendation] = {}
        ids: list[str] = []
        for recommendation in ranked:
            by_item[recommendation.item_id] = recommendation
            ids.append(recommendation.item_id)
        popularity = self.sources.popularity
        kept = self.near_duplicates.select(user.history, ids, popularity.ranking, k)
        selected: list[Recommendation] = []
        for item_id in kept:
            if item_id in by_item:
                selected.append(by_item[item_id])
            else:
                selected.append(self.describe(item_id, float(popularity.counts.get(item_id, 0))))
        return selected

    def search(self, query: str, limit: int) -> list[Recommendation]:
        """Products whose title matches every word of the query; popular products without one."""
        if not query.split():
            return self.popular(set(), limit)
        return self._describe_all(search_items(self.search_table, query, limit))

    def _final_scores(
        self, frame: pl.DataFrame, ranked: list[str]
    ) -> list[tuple[str, float | None]]:
        """Reranker scores of the selected items, in rank order."""
        raw = self.booster.predict(
            frame.select(FEATURES).to_numpy(), num_iteration=self.booster.best_iteration
        )
        by_item: dict[str, float] = {}
        for item, score in zip(frame["item_id"].to_list(), raw, strict=True):
            by_item[item] = float(score)
        scored: list[tuple[str, float | None]] = []
        for item in ranked:
            scored.append((item, by_item.get(item)))
        return scored

    def info(self) -> dict[str, Any]:
        """Size of the shop: catalog, customers with a history, cutoff ("today")."""
        return {
            "items": len(self.catalog),
            "users": len(self.histories),
            "cutoff": self.sources.cutoff.date().isoformat(),
        }

    def sample_users(self, limit: int, min_history: int) -> list[dict[str, Any]]:
        """Users with at least `min_history` purchases, most active first (for the demo picker)."""
        candidates: list[tuple[int, str]] = []
        for user_id, events in self.histories.items():
            if len(events) >= min_history:
                candidates.append((len(events), user_id))
        candidates.sort(key=lambda pair: (-pair[0], pair[1]))
        users: list[dict[str, Any]] = []
        for count, user_id in candidates[:limit]:
            users.append({"user_id": user_id, "purchases": count})
        return users


def search_table(items: pl.DataFrame, popularity: dict[str, int]) -> pl.DataFrame:
    """Lower-cased titles with the recent popularity of each product (search index)."""
    ids: list[str] = []
    counts: list[float] = []
    for item_id in items["item_id"].to_list():
        ids.append(item_id)
        counts.append(float(popularity.get(item_id, 0)))
    return pl.DataFrame(
        {
            "item_id": ids,
            "title": items["title"].fill_null("").str.to_lowercase(),
            "pop": counts,
        }
    )


def search_items(table: pl.DataFrame, query: str, limit: int) -> list[tuple[str, float | None]]:
    """Case-insensitive title search: every word must start a word of the title.

    Sorted by relevance tier (the query as a phrase before scattered words), then by recent
    popularity, then by id.
    """
    words = query.lower().split()
    found = table.filter(_all_words(words)).with_columns(_match_tier(" ".join(words)).alias("tier"))
    top = found.sort(["tier", "pop", "item_id"], descending=[False, True, False]).head(limit)
    scored: list[tuple[str, float | None]] = []
    for item_id, popularity in top.select("item_id", "pop").iter_rows():
        scored.append((item_id, popularity))
    return scored


def _word_start(text: str) -> str:
    """Regex matching `text` at the start of a word (case already lowered)."""
    return r"(^|\W)" + re.escape(text)


def _all_words(words: list[str]) -> pl.Expr:
    """Filter: the title contains every query word, each at the start of a word."""
    condition = pl.lit(True)
    for word in words:
        condition = condition & pl.col("title").str.contains(_word_start(word))
    return condition


def _match_tier(phrase: str) -> pl.Expr:
    """Relevance tier: 0 when the title contains the query as a phrase, 1 for scattered words."""
    return pl.when(pl.col("title").str.contains(_word_start(phrase))).then(0).otherwise(1)


def histories_before(
    interactions: pl.DataFrame, cutoff: datetime
) -> dict[str, list[tuple[str, datetime]]]:
    """User histories (item, time) strictly before the cutoff."""
    grouped = (
        interactions.filter(pl.col("timestamp") < cutoff)
        .sort(["user_id", "timestamp"])
        .group_by("user_id", maintain_order=True)
        .agg("item_id", "timestamp")
    )
    histories: dict[str, list[tuple[str, datetime]]] = {}
    for user_id, items, times in grouped.iter_rows():
        events: list[tuple[str, datetime]] = []
        for item, timestamp in zip(items, times, strict=True):
            events.append((item, timestamp))
        histories[user_id] = events
    return histories


def qdrant_neighbours(
    client: Any, collection: str, rows: dict[str, int], general_n: int, new_n: int
) -> Callable[[str], list[tuple[str, float]]]:
    """Cached neighbour lookup in Qdrant: general top-n plus top-n among new products."""
    from shoprec.serving.vector_store import similar_items

    @lru_cache(maxsize=NEIGHBOUR_CACHE_SIZE)
    def neighbours(item_id: str) -> list[tuple[str, float]]:
        """Neighbours of one product (point id = embedding row)."""
        point_id = rows.get(item_id)
        if point_id is None:
            return []
        found = similar_items(client, collection, item_id, general_n, point_id=point_id)
        if new_n > 0:
            found = found + similar_items(
                client, collection, item_id, new_n, only_new=True, point_id=point_id
            )
        return found

    return neighbours


def load_service(settings: Any, params: dict[str, Any], qdrant: Any | None) -> RecommenderService:
    """Fit/load every component of one category at SPLIT_CUTOFF_DATE (the shop's "today")."""
    from shoprec.models.embeddings import load_embeddings
    from shoprec.models.reranker import load_booster
    from shoprec.pipeline import load_tables
    from shoprec.system import build_sources, tuned_config

    interactions, items = load_tables(settings)
    models_dir: Path = settings.category_models_dir
    embeddings = load_embeddings(models_dir / "embeddings")
    sources = build_sources(
        interactions,
        items,
        embeddings,
        settings.cutoff,
        params,
        models_dir / "sasrec" / "sasrec_full.pt",
        settings.device,
        settings.metrics_path,
    )
    rows = sources.similar.index.row
    if qdrant is not None:
        sources.similar.neighbour_fn = qdrant_neighbours(
            qdrant, settings.collection, rows, params["similar"]["candidates_per_query"], 0
        )
    accent = tuned_config("similar_fused_new", settings.metrics_path)
    similar_block = SimilarItemsRecommender(
        index=sources.similar.index,
        history_items=params["similar"]["history_items"],
        candidates_per_query=params["similar"]["candidates_per_query"],
        recency_decay=params["similar"]["recency_decay"],
        new_items=sources.similar.new_items,
        new_item_boost=accent["new_item_boost"],
        new_candidates_per_query=accent["new_candidates_per_query"],
        fallback=sources.popularity.ranking,
    )
    if qdrant is not None:
        similar_block.neighbour_fn = qdrant_neighbours(
            qdrant,
            settings.collection,
            rows,
            params["similar"]["candidates_per_query"],
            accent["new_candidates_per_query"],
        )
    booster_path = models_dir / "reranker" / "model.txt"
    booster = load_booster(booster_path) if booster_path.exists() else None
    categories: dict[str, str] = {}
    categories_path = models_dir / "categories.parquet"
    if categories_path.exists():
        table = pl.read_parquet(categories_path)
        for item_id, name in table.select("item_id", "category").iter_rows():
            categories[item_id] = name
    return RecommenderService(
        sources,
        items,
        histories_before(interactions, settings.cutoff),
        booster,
        params["reranker"]["candidates_per_source"],
        params["similar"]["history_items"],
        similar_block,
        categories,
        settings.category,
        near_duplicate_filter(params["shopping"], sources.similar.index, categories),
        params["shopping"]["overfetch"],
    )


def near_duplicate_filter(
    shopping: dict[str, Any], index: Any, categories: dict[str, str]
) -> NearDuplicateFilter | None:
    """Filter of the shopping mode from params.toml [shopping] (None when disabled: > 1)."""
    threshold = shopping["near_duplicate_threshold"]
    if threshold > 1 or not categories:
        return None
    return NearDuplicateFilter(
        index.vectors, index.row, categories, threshold, shopping["ignored_categories"]
    )
