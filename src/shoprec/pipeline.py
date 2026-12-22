"""Load the processed data, the temporal split and the evaluation population in one place."""

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

import polars as pl

from shoprec.config import Settings
from shoprec.data.split import (
    EvalUser,
    TemporalSplit,
    build_eval_users,
    sample_eval_users,
    temporal_split,
)


@dataclass
class Context:
    """Everything an experiment needs: items, split and evaluation users."""

    items: pl.DataFrame
    split: TemporalSplit
    users: list[EvalUser]
    train_items: set[str]
    catalog_size: int

    @property
    def cutoff(self) -> datetime:
        """Cutoff date of the split."""
        return self.split.cutoff


def build_context(
    interactions: pl.DataFrame,
    items: pl.DataFrame,
    cutoff: datetime,
    end: datetime | None,
    max_users: int = 0,
    seed: int = 0,
) -> Context:
    """Split interactions at `cutoff` and build the (optionally sampled) evaluation users."""
    split = temporal_split(interactions, cutoff, end)
    users = sample_eval_users(build_eval_users(split), max_users, seed)
    train_items = set(split.train["item_id"].unique().to_list())
    return Context(items, split, users, train_items, items.height)


def load_tables(settings: Settings) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Read the interactions and items Parquet tables."""
    interactions = pl.read_parquet(settings.processed_dir / "interactions.parquet")
    items = pl.read_parquet(settings.processed_dir / "items.parquet")
    return interactions, items


def context_at(
    settings: Settings,
    params: dict[str, Any],
    tables: tuple[pl.DataFrame, pl.DataFrame],
    cutoff: datetime,
    end: datetime | None,
) -> Context:
    """Context at `cutoff` with the evaluation-user cap of the category (eval.max_users)."""
    interactions, items = tables
    return build_context(
        interactions, items, cutoff, end, params["eval"]["max_users"], settings.seed
    )


def load_context(settings: Settings, params: dict[str, Any]) -> Context:
    """Test context: train before SPLIT_CUTOFF_DATE, evaluate after it."""
    return context_at(settings, params, load_tables(settings), settings.cutoff, None)


def load_validation_context(settings: Settings, params: dict[str, Any]) -> Context:
    """Validation context: train before cutoff - window, evaluate on the window before cutoff."""
    validation_cutoff = settings.cutoff - timedelta(days=params["split"]["rerank_window_days"])
    return context_at(settings, params, load_tables(settings), validation_cutoff, settings.cutoff)
