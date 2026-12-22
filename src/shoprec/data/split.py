"""Strict temporal split: train on the past, evaluate on the following period."""

import random
from dataclasses import dataclass
from datetime import datetime, timedelta

import polars as pl


@dataclass(frozen=True)
class TemporalSplit:
    """Interactions before the cutoff (train) and from the cutoff on (test)."""

    train: pl.DataFrame
    test: pl.DataFrame
    cutoff: datetime


def temporal_split(
    interactions: pl.DataFrame, cutoff: datetime, end: datetime | None = None
) -> TemporalSplit:
    """Split interactions on a cutoff date; the test part optionally stops at `end`."""
    train = interactions.filter(pl.col("timestamp") < cutoff)
    test = interactions.filter(pl.col("timestamp") >= cutoff)
    if end is not None:
        test = test.filter(pl.col("timestamp") < end)
    return TemporalSplit(train=train, test=test, cutoff=cutoff)


def rerank_split(
    interactions: pl.DataFrame, cutoff: datetime, window_days: int
) -> tuple[TemporalSplit, TemporalSplit]:
    """Return (fit, test) splits: `fit` labels the window just before the cutoff."""
    rerank_cutoff = cutoff - timedelta(days=window_days)
    fit_split = temporal_split(interactions, rerank_cutoff, end=cutoff)
    test_split = temporal_split(interactions, cutoff)
    return fit_split, test_split


@dataclass(frozen=True)
class EvalUser:
    """A test user: ordered train history and the set of items bought in the test window."""

    user_id: str
    history: list[str]
    history_times: list[datetime]
    targets: set[str]


def build_eval_users(split: TemporalSplit) -> list[EvalUser]:
    """Build the evaluation population: test users that have at least one train interaction."""
    histories = (
        split.train.sort(["user_id", "timestamp"])
        .group_by("user_id", maintain_order=True)
        .agg(pl.col("item_id").alias("history"), pl.col("timestamp").alias("times"))
    )
    targets = split.test.group_by("user_id").agg(pl.col("item_id").unique().alias("targets"))
    joined = histories.join(targets, on="user_id", how="inner").sort("user_id")
    users: list[EvalUser] = []
    for row in joined.iter_rows(named=True):
        users.append(
            EvalUser(
                user_id=row["user_id"],
                history=list(row["history"]),
                history_times=list(row["times"]),
                targets=set(row["targets"]),
            )
        )
    return users


def sample_eval_users(users: list[EvalUser], max_users: int, seed: int) -> list[EvalUser]:
    """Fixed random subset of `max_users` users (all users when 0), kept in user-id order."""
    if max_users <= 0 or len(users) <= max_users:
        return users
    chosen = set(random.Random(seed).sample(range(len(users)), max_users))
    kept: list[EvalUser] = []
    for position, user in enumerate(users):
        if position in chosen:
            kept.append(user)
    return kept


def user_histories(interactions: pl.DataFrame) -> dict[str, list[str]]:
    """Return each user's items ordered by time."""
    grouped = (
        interactions.sort(["user_id", "timestamp"])
        .group_by("user_id", maintain_order=True)
        .agg(pl.col("item_id"))
    )
    histories: dict[str, list[str]] = {}
    for user_id, items in grouped.iter_rows():
        histories[user_id] = list(items)
    return histories
