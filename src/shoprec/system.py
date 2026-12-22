"""Assemble every fitted component for a cutoff (used by the reranker step and the API)."""

from datetime import datetime
from pathlib import Path
from typing import Any

import polars as pl

from shoprec.config import resolve_device
from shoprec.features.candidates import Sources, item_sale_dates, item_stores
from shoprec.models.cooccurrence import CooccurrenceRecommender
from shoprec.models.embeddings import ItemEmbeddings
from shoprec.models.popularity import PopularityRecommender
from shoprec.models.sasrec import SasrecRecommender, load_checkpoint
from shoprec.models.similar import ExactIndex, SimilarItemsRecommender
from shoprec.results import load_results


def tuned_config(key: str, results_path: Path) -> dict[str, Any]:
    """Configuration selected on validation for an experiment of results/<category>/metrics.json."""
    results = load_results(results_path)
    if key not in results:
        raise KeyError(f"run the step that produces '{key}' first")
    return results[key]["config"]


def build_sources(
    interactions: pl.DataFrame,
    items: pl.DataFrame,
    embeddings: ItemEmbeddings,
    cutoff: datetime,
    params: dict[str, Any],
    sasrec_path: Path | None,
    device: str,
    results_path: Path,
) -> Sources:
    """Fit popularity, co-occurrence and similarity on data before `cutoff`; load SASRec."""
    train = interactions.filter(pl.col("timestamp") < cutoff)
    popularity = PopularityRecommender(params["popularity"]["recent_window_days"]).fit(
        train, cutoff
    )
    popularity_all = PopularityRecommender(None).fit(train, cutoff)
    cooc_config = tuned_config("cooccurrence", results_path)
    cooccurrence = CooccurrenceRecommender(
        max_items=params["cooc"]["max_items"],
        window_days=cooc_config["window_days"],
        normalization=cooc_config["normalization"],
        recency_decay=cooc_config["recency_decay"],
        neighbors=params["cooc"]["neighbors"],
        fallback=popularity.ranking,
        min_count=cooc_config["min_count"],
    ).fit(train, cutoff)
    sim_config = tuned_config("similar_fused", results_path)
    train_items = set(train["item_id"].unique().to_list())
    similar = SimilarItemsRecommender(
        index=ExactIndex(embeddings.item_ids, embeddings.fused(sim_config["text_weight"])),
        history_items=params["similar"]["history_items"],
        candidates_per_query=params["similar"]["candidates_per_query"],
        recency_decay=params["similar"]["recency_decay"],
        new_items=set(embeddings.item_ids) - train_items,
        new_item_boost=sim_config["new_item_boost"],
        new_candidates_per_query=sim_config["new_candidates_per_query"],
        fallback=popularity.ranking,
    )
    sasrec = None
    if sasrec_path is not None and sasrec_path.exists():
        device = resolve_device(device)
        model, vocab, _ = load_checkpoint(sasrec_path, device)
        sasrec = SasrecRecommender(model, vocab, popularity.ranking, device)
    first_sale, last_sale = item_sale_dates(train, cutoff)
    return Sources(
        cutoff,
        popularity,
        popularity_all,
        cooccurrence,
        similar,
        sasrec,
        embeddings,
        first_sale,
        last_sale,
        item_stores(items),
    )
