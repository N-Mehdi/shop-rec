from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


def _item(index, new=False):
    return {
        "item_id": f"i{index}",
        "title": f"Product {index}",
        "price": 9.5,
        "image_url": None,
        "score": 0.5,
        "is_new": new,
    }


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


CALLS = []
CATEGORIES = [
    {
        "name": "Video_Games",
        "label": "Video Games",
        "items": 25,
        "users": 9,
        "cutoff": "2022-01-01",
    },
    {
        "name": "Toys_and_Games",
        "label": "Toys and Games",
        "items": 16,
        "users": 4,
        "cutoff": "2022-01-01",
    },
]


def fake_get(url, params=None, timeout=None):
    CALLS.append((url, dict(params or {})))
    if url.endswith("/categories"):
        return FakeResponse(CATEGORIES)
    if url.endswith("/users"):
        return FakeResponse([{"user_id": "u1", "purchases": 4}])
    if url.endswith("/history"):
        items = []
        for index in range(3):
            row = _item(index)
            row["date"] = "2021-05-01"
            items.append(row)
        return FakeResponse({"user_id": "u1", "items": items})
    block = url.rsplit("/", 1)[-1]
    items = []
    for index in range(10, 15):
        items.append(_item(index, new=index == 10))
    return FakeResponse({"user_id": "u1", "block": block, "items": items, "latency_ms": 12.0})


@pytest.fixture(autouse=True)
def clear_cache():
    import streamlit as st

    st.cache_data.clear()


@pytest.fixture
def app(monkeypatch):
    import requests

    monkeypatch.setattr(requests, "get", fake_get)
    return AppTest.from_file(str(APP), default_timeout=30)


def test_shop_page_renders_history_and_four_blocks(app):
    CALLS.clear()
    app.run()
    assert not app.exception
    assert app.title[0].value == "🛍️ shop-rec · Video Games store"
    for url, params in CALLS:
        if "/recommendations/" in url or url.endswith("/users"):
            assert params["category"] == "Video_Games"
    subheaders = []
    for element in app.subheader:
        subheaders.append(element.value)
    assert subheaders[0] == "Purchase history (3)"
    for title in (
        "Top picks for you",
        "Recommended for you",
        "Frequently bought together",
        "Similar products",
    ):
        assert title in subheaders
    new_badges = 0
    for element in app.caption:
        if "🆕 new" in element.value:
            new_badges += 1
    assert new_badges == 4  # one new product in each of the four blocks


def test_api_down_shows_an_error(monkeypatch):
    import requests

    def broken(*args, **kwargs):
        raise requests.ConnectionError("down")

    monkeypatch.setattr(requests, "get", broken)
    app = AppTest.from_file(str(APP), default_timeout=30)
    app.run()
    assert "API unreachable" in app.error[0].value


def test_category_picker_switches_the_shop(app):
    CALLS.clear()
    app.run()
    app.sidebar.selectbox[0].set_value(1).run()
    assert not app.exception
    assert app.title[0].value == "🛍️ shop-rec · Toys and Games store"
    requested = set()
    for url, params in CALLS:
        if "/recommendations/" in url:
            requested.add(params["category"])
    assert "Toys_and_Games" in requested
