"""A small synthetic shop (items, purchases, embeddings, tuned configs) for integration tests."""

import json
import random
from datetime import datetime, timedelta

import numpy as np
import polars as pl

from shoprec.models.embeddings import ItemEmbeddings, normalize

CUTOFF = datetime(2022, 1, 1)
FIT_CUTOFF = datetime(2021, 7, 1)
N_ITEMS = 40
N_USERS = 120


def items_table() -> pl.DataFrame:
    rows = []
    for index in range(N_ITEMS):
        rows.append(
            {
                "item_id": f"i{index}",
                "title": f"Product {index}",
                "description": "",
                "features": "",
                "store": f"store{index % 5}",
                "main_category": "Toys & Games",
                "categories": ["Toys & Games", f"Type {index // 10}"],
                "price": float(index) + 0.99,
                "image_url": f"https://img/{index}.jpg",
                "thumb_url": None,
            }
        )
    return pl.DataFrame(rows)


def interactions_table() -> pl.DataFrame:
    rng = random.Random(0)
    rows = []
    start = datetime(2020, 1, 1)
    for user in range(N_USERS):
        group = user % 4  # users of a group buy neighbouring items
        base = group * 10
        moments = sorted(rng.sample(range(0, 1000), 5))
        for step, offset in enumerate(moments):
            item = base + (step * 2 + rng.randint(0, 1)) % 10
            rows.append(
                {
                    "user_id": f"u{user}",
                    "item_id": f"i{item}",
                    "timestamp": start + timedelta(days=offset),
                    "rating": 5.0,
                    "verified_purchase": True,
                }
            )
    frame = pl.DataFrame(rows)
    return (
        frame.sort("timestamp")
        .unique(["user_id", "item_id"], keep="first")
        .sort(["user_id", "timestamp"])
    )


def embeddings() -> ItemEmbeddings:
    rng = np.random.default_rng(0)
    centres = rng.normal(size=(4, 8))
    text = []
    for index in range(N_ITEMS):
        text.append(centres[index // 10] + 0.3 * rng.normal(size=8))
    image = normalize(rng.normal(size=(N_ITEMS, 6)))
    ids = []
    for index in range(N_ITEMS):
        ids.append(f"i{index}")
    return ItemEmbeddings(ids, normalize(np.array(text)), image, np.ones(N_ITEMS, dtype=bool))


def params() -> dict:
    return {
        "popularity": {"recent_window_days": 365},
        "cooc": {"max_items": 50, "neighbors": 20},
        "similar": {"history_items": 3, "candidates_per_query": 10, "recency_decay": 0.8},
        "reranker": {
            "candidates_per_source": 10,
            "num_leaves": 4,
            "learning_rate": 0.1,
            "n_estimators": 20,
            "min_child_samples": 1,
            "feature_fraction": 1.0,
            "bagging_fraction": 1.0,
            "truncation_level": 10,
            "early_stopping_rounds": 5,
            "valid_fraction": 0.3,
        },
        "eval": {"k": 5},
    }


def write_results(path) -> None:
    results = {
        "cooccurrence": {
            "step": 2,
            "model": "c",
            "metrics": {},
            "config": {
                "window_days": 3650,
                "normalization": "count",
                "recency_decay": 1.0,
                "min_count": 1,
            },
        },
        "similar_fused": {
            "step": 3,
            "model": "s",
            "metrics": {},
            "config": {"text_weight": 0.75, "new_item_boost": 0.0, "new_candidates_per_query": 0},
        },
        "similar_fused_new": {
            "step": 3,
            "model": "s",
            "metrics": {},
            "config": {"text_weight": 0.75, "new_item_boost": 0.1, "new_candidates_per_query": 3},
        },
    }
    path.write_text(json.dumps(results))
