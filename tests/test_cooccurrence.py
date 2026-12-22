from datetime import datetime

import polars as pl

from shoprec.data.split import EvalUser
from shoprec.models.cooccurrence import CooccurrenceRecommender, count_pairs


def _frame(rows):
    data = []
    for user, item, day in rows:
        data.append({"user_id": user, "item_id": item, "timestamp": datetime.fromisoformat(day)})
    return pl.DataFrame(data)


TRAIN = _frame(
    [
        ("u1", "a", "2021-01-01"),
        ("u1", "b", "2021-01-05"),
        ("u2", "a", "2021-02-01"),
        ("u2", "b", "2021-02-03"),
        ("u3", "a", "2021-03-01"),
        ("u3", "c", "2021-03-02"),
        ("u4", "a", "2019-01-01"),
        ("u4", "d", "2021-06-01"),  # far apart in time
    ]
)
CUTOFF = datetime(2022, 1, 1)


def _model(**overrides):
    params = {
        "max_items": 50,
        "window_days": 30,
        "normalization": "count",
        "recency_decay": 1.0,
        "neighbors": 10,
        "fallback": ["p1", "p2", "a"],
        "min_count": 1,
    }
    params.update(overrides)
    return CooccurrenceRecommender(**params).fit(TRAIN, CUTOFF)


def test_pairs_respect_time_window():
    pairs = count_pairs(TRAIN, CUTOFF, max_items=50, window_days=30)
    found = set()
    for a, b, _ in pairs.iter_rows():
        found.add((a, b))
    assert ("a", "b") in found and ("b", "a") in found
    assert ("a", "d") not in found


def test_neighbours_sorted_by_count_and_min_count_filters_noise():
    model = _model()
    assert model.similar_items("a", 2) == [("b", 2.0), ("c", 1.0)]
    strict = _model(min_count=2)
    assert strict.similar_items("a", 5) == [("b", 2.0)]
    assert strict.similar_items("c", 5) == []


def test_recommend_excludes_history_and_fills_with_fallback():
    model = _model()
    user = EvalUser("x", ["a"], [], {"b"})
    assert model.recommend(user, 4) == ["b", "c", "p1", "p2"]


def test_future_pairs_are_ignored():
    future = _frame([("u9", "a", "2023-01-01"), ("u9", "z", "2023-01-02")])
    model = CooccurrenceRecommender(50, 30, "count", 1.0, 10, [], 1).fit(
        pl.concat([TRAIN, future]), CUTOFF
    )
    neighbours = []
    for item, _ in model.similar_items("a", 10):
        neighbours.append(item)
    assert "z" not in neighbours


def test_cosine_normalisation_penalises_popular_items():
    model = _model(normalization="cosine")
    scores = dict(model.similar_items("a", 5))
    assert scores["b"] > scores["c"]
    assert scores["b"] < 2.0
