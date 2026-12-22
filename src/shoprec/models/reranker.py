"""LightGBM LambdaRank reranker over the merged candidates of every source."""

import random
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl

from shoprec.data.split import EvalUser


def users_with_positive(frame: pl.DataFrame) -> pl.DataFrame:
    """Keep users that have at least one positive candidate (others carry no ranking signal)."""
    positives = frame.group_by("user_id").agg(pl.col("label").max().alias("has_positive"))
    keep = positives.filter(pl.col("has_positive") == 1).select("user_id")
    return frame.join(keep, on="user_id", how="semi")


def _dataset(frame: pl.DataFrame, features: list[str]) -> lgb.Dataset:
    """LightGBM dataset grouped by user (rows must be contiguous per user)."""
    frame = frame.sort("user_id", maintain_order=True)
    groups = frame.group_by("user_id", maintain_order=True).len()["len"].to_numpy()
    return lgb.Dataset(frame.select(features).to_numpy(), label=frame["label"].to_numpy(),
                       group=groups, feature_name=features, free_raw_data=False)


def split_users(frame: pl.DataFrame, valid_fraction: float, seed: int) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Random user-level split for early stopping."""
    users = sorted(frame["user_id"].unique().to_list())
    random.Random(seed).shuffle(users)
    cut = int(len(users) * valid_fraction)
    valid_users = pl.DataFrame({"user_id": users[:cut]})
    valid = frame.join(valid_users, on="user_id", how="semi")
    train = frame.join(valid_users, on="user_id", how="anti")
    return train, valid


def train_reranker(frame: pl.DataFrame, features: list[str], params: dict[str, Any], seed: int,
                   k: int) -> lgb.Booster:
    """Fit LambdaRank with early stopping on a held-out set of users."""
    labelled = users_with_positive(frame)
    train, valid = split_users(labelled, params["valid_fraction"], seed)
    config = {
        "objective": "lambdarank",
        "metric": "ndcg",
        "ndcg_eval_at": [k],
        "learning_rate": params["learning_rate"],
        "num_leaves": params["num_leaves"],
        "min_child_samples": params["min_child_samples"],
        "feature_fraction": params["feature_fraction"],
        "bagging_fraction": params["bagging_fraction"],
        "bagging_freq": 1,
        "lambdarank_truncation_level": params["truncation_level"],
        "seed": seed,
        "deterministic": True,
        "verbose": -1,
    }
    train_set = _dataset(train, features)
    valid_set = _dataset(valid, features)
    return lgb.train(config, train_set, num_boost_round=params["n_estimators"],
                     valid_sets=[valid_set], valid_names=["valid"],
                     callbacks=[lgb.early_stopping(params["early_stopping_rounds"], verbose=False)])


def rank_candidates(booster: lgb.Booster, frame: pl.DataFrame, features: list[str],
                    k: int) -> dict[str, list[str]]:
    """Top-k items per user by reranker score."""
    scores = booster.predict(frame.select(features).to_numpy(), num_iteration=booster.best_iteration)
    scored = frame.select("user_id", "item_id").with_columns(pl.Series("score", scores))
    top = (
        scored.sort(["user_id", "score", "item_id"], descending=[False, True, False])
        .group_by("user_id", maintain_order=True)
        .head(k)
        .group_by("user_id", maintain_order=True)
        .agg("item_id")
    )
    lists: dict[str, list[str]] = {}
    for user_id, items in top.iter_rows():
        lists[user_id] = list(items)
    return lists


def candidate_recall(frame: pl.DataFrame, users: list[EvalUser]) -> float:
    """Share of each user's targets present in their candidate pool (upper bound of recall)."""
    pools = frame.group_by("user_id").agg("item_id")
    pool: dict[str, set[str]] = {}
    for user_id, items in pools.iter_rows():
        pool[user_id] = set(items)
    total = 0.0
    for user in users:
        total += len(user.targets & pool.get(user.user_id, set())) / len(user.targets)
    return total / max(len(users), 1)


def importance(booster: lgb.Booster) -> list[tuple[str, float]]:
    """Gain importance of each feature, sorted."""
    gains = booster.feature_importance(importance_type="gain")
    pairs: list[tuple[str, float]] = []
    for name, gain in zip(booster.feature_name(), gains, strict=True):
        pairs.append((name, float(gain)))
    pairs.sort(key=lambda pair: -pair[1])
    return pairs


def save_booster(booster: lgb.Booster, path: Path) -> None:
    """Write the model in LightGBM text format."""
    path.parent.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(path), num_iteration=booster.best_iteration)


def load_booster(path: Path) -> lgb.Booster:
    """Read a model saved with `save_booster`."""
    return lgb.Booster(model_file=str(path))


def as_numpy(values: list[float]) -> np.ndarray:
    """Float32 array helper."""
    return np.asarray(values, dtype=np.float32)
