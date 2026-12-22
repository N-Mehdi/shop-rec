from datetime import datetime

import polars as pl

from shoprec.data.split import EvalUser, temporal_split
from shoprec.models.popularity import PopularityRecommender


def _user(history):
    return EvalUser(user_id="x", history=history, history_times=[], targets={"z"})


def test_popularity_ranks_by_count_and_excludes_history(interactions, cutoff):
    model = PopularityRecommender().fit(temporal_split(interactions, cutoff).train, cutoff)
    assert model.ranking[0] == "a"
    assert model.recommend(_user([]), 2) == ["a", "b"]
    assert "a" not in model.recommend(_user(["a"]), 3)


def test_popularity_ignores_future_events(interactions, cutoff):
    reference = PopularityRecommender().fit(
        interactions.filter(pl.col("timestamp") < cutoff), cutoff
    )
    future = pl.DataFrame(
        {
            "user_id": ["f"] * 5,
            "item_id": ["zz"] * 5,
            "timestamp": [datetime(2023, 1, 1)] * 5,
            "rating": [5.0] * 5,
            "verified_purchase": [True] * 5,
        }
    )
    leaky_input = pl.concat([interactions, future])
    model = PopularityRecommender().fit(leaky_input, cutoff)
    assert model.ranking == reference.ranking


def test_recent_window_drops_old_events(interactions, cutoff):
    model = PopularityRecommender(window_days=30).fit(interactions, cutoff)
    assert model.ranking == ["a"]
