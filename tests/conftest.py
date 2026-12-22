from datetime import datetime

import polars as pl
import pytest

CUTOFF = datetime(2022, 1, 1)


def _row(user: str, item: str, day: str) -> dict:
    return {
        "user_id": user,
        "item_id": item,
        "timestamp": datetime.fromisoformat(day),
        "rating": 5.0,
        "verified_purchase": True,
    }


@pytest.fixture
def cutoff() -> datetime:
    return CUTOFF


@pytest.fixture
def interactions() -> pl.DataFrame:
    rows = []
    for user, item, day in [
        ("u1", "a", "2021-01-01"),
        ("u1", "b", "2021-02-01"),
        ("u1", "c", "2022-02-01"),
        ("u2", "a", "2021-03-01"),
        ("u2", "c", "2021-04-01"),
        ("u2", "d", "2022-03-01"),
        ("u3", "b", "2021-05-01"),
        ("u3", "a", "2021-06-01"),
        ("u4", "e", "2022-01-01"),
        ("u4", "a", "2022-01-05"),
        ("u5", "a", "2021-12-31"),
        ("u5", "new1", "2022-06-01"),
        ("u5", "b", "2022-07-01"),
    ]:
        rows.append(_row(user, item, day))
    return pl.DataFrame(rows)
