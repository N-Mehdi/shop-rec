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
        "max_basket_items": 3,
    },
    {
        "name": "Toys_and_Games",
        "label": "Toys and Games",
        "items": 16,
        "users": 4,
        "cutoff": "2022-01-01",
        "max_basket_items": 3,
    },
]


def fake_get(url, params=None, timeout=None):
    CALLS.append((url, dict(params or {})))
    if url.endswith("/categories"):
        return FakeResponse(CATEGORIES)
    if url.endswith("/items/search"):
        items = []
        for index in range(20, 25):
            items.append(_item(index))
        return FakeResponse({"query": params["q"], "items": items, "latency_ms": 3.0})
    if url.endswith("/users"):
        return FakeResponse([{"user_id": "u1", "purchases": 4}])
    if url.endswith("/history"):
        items = []
        for index in range(3):
            row = _item(index)
            row["date"] = "2021-05-01"
            items.append(row)
        return FakeResponse({"user_id": "u1", "items": items})
    if url.endswith("/similar") and "/items/" in url:
        items = []
        for index in range(40, 45):
            items.append(_item(index))
        return FakeResponse({"block": "item-similar", "items": items, "latency_ms": 4.0})
    block = url.rsplit("/", 1)[-1]
    items = []
    for index in range(10, 15):
        items.append(_item(index, new=index == 10))
    return FakeResponse({"user_id": "u1", "block": block, "items": items, "latency_ms": 12.0})


POSTS = []


def fake_post(url, json=None, timeout=None):
    POSTS.append((url, json))
    blocks = {}
    for name in ("for-you", "bought-together", "final"):
        items = []
        for index in range(30, 35):
            items.append(_item(index, new=index == 30))
        blocks[name] = items
    body = {"category": json["category"], "items": json["items"], "blocks": blocks}
    body["latency_ms"] = 20.0
    return FakeResponse(body)


@pytest.fixture(autouse=True)
def clear_cache():
    import streamlit as st

    st.cache_data.clear()


@pytest.fixture
def app(monkeypatch):
    import requests

    monkeypatch.setattr(requests, "get", fake_get)
    monkeypatch.setattr(requests, "post", fake_post)
    CALLS.clear()
    POSTS.clear()
    return AppTest.from_file(str(APP), default_timeout=30)


def customer_mode(app):
    app.run()
    app.sidebar.radio[0].set_value("Existing customer").run()
    return app


def test_customer_mode_renders_history_and_four_blocks(app):
    customer_mode(app)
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
    customer_mode(app)
    app.sidebar.selectbox[0].set_value(1).run()
    assert not app.exception
    assert app.title[0].value == "🛍️ shop-rec · Toys and Games store"
    requested = set()
    for url, params in CALLS:
        if "/recommendations/" in url:
            requested.add(params["category"])
    assert "Toys_and_Games" in requested


def basket_of_last_post():
    return POSTS[-1][1]["items"]


def sidebar_headers(app):
    headers = []
    for element in app.sidebar.header:
        headers.append(element.value)
    return headers


def test_shopping_is_the_default_mode(app):
    app.run()
    assert not app.exception
    assert app.sidebar.radio[0].value == "Go shopping"
    assert "🛒 Basket (0)" in sidebar_headers(app)
    subheaders = []
    for element in app.subheader:
        subheaders.append(element.value)
    assert subheaders == [
        "Popular right now",
        "Recommended next",
        "Frequently bought together",
        "Top picks for your basket",
    ]
    assert POSTS[-1][1] == {"category": "Video_Games", "items": [], "k": 10}


def test_search_sends_the_query(app):
    app.run()
    app.text_input[0].input("lego").run()
    assert app.subheader[0].value == "Results for “lego”"
    searched = []
    for url, params in CALLS:
        if url.endswith("/items/search"):
            searched.append(params["q"])
    assert "lego" in searched


def test_add_remove_and_empty_the_basket(app):
    app.run()
    app.button(key="add-search-i20").click().run()
    assert basket_of_last_post() == ["i20"]
    assert "🛒 Basket (1)" in sidebar_headers(app)
    assert app.button(key="add-search-i20").disabled  # shown as "In basket"
    app.button(key="add-final-i31").click().run()  # from a recommendation block
    assert basket_of_last_post() == ["i20", "i31"]
    app.button(key="remove-i20").click().run()
    assert basket_of_last_post() == ["i31"]
    app.button(key="add-search-i22").click().run()
    app.button(key="empty-basket").click().run()
    assert basket_of_last_post() == []


def test_full_basket_disables_adding(app):
    app.run()
    for item_id in ("i20", "i21", "i22"):
        app.button(key=f"add-search-{item_id}").click().run()
    assert basket_of_last_post() == ["i20", "i21", "i22"]
    assert app.button(key="add-search-i23").disabled
    assert "full" in app.sidebar.warning[0].value


def test_basket_is_emptied_when_the_category_changes(app):
    app.run()
    app.button(key="add-search-i20").click().run()
    assert basket_of_last_post() == ["i20"]
    app.sidebar.selectbox[0].set_value(1).run()
    assert POSTS[-1][1]["category"] == "Toys_and_Games"
    assert basket_of_last_post() == []


def subheaders_of(app):
    values = []
    for element in app.subheader:
        values.append(element.value)
    return values


def similar_calls():
    found = []
    for url, params in CALLS:
        if "/items/" in url and url.endswith("/similar"):
            found.append((url.split("/items/")[1], params))
    return found


def test_see_similar_opens_alternatives_below_the_clicked_row(app):
    app.run()
    assert "Similar products" not in subheaders_of(app)
    app.button(key="similar-bought-together-i31").click().run()
    assert not app.exception
    assert similar_calls()[-1] == ("i31/similar", {"k": 10, "category": "Video_Games"})
    assert subheaders_of(app) == [
        "Popular right now",
        "Recommended next",
        "Frequently bought together",
        "Alternatives to “Product 31”",
        "Top picks for your basket",
    ]
    app.button(key="add-alternatives-i41").click().run()  # alternatives can be bought
    assert basket_of_last_post() == ["i41"]
    app.button(key="close-similar").click().run()
    assert "Alternatives to “Product 31”" not in subheaders_of(app)


def test_see_similar_of_a_basket_item_and_reset_on_category_change(app):
    app.run()
    app.button(key="add-search-i20").click().run()
    app.button(key="similar-basket-i20").click().run()
    assert subheaders_of(app)[0] == "Alternatives to “Product 20”"
    app.sidebar.selectbox[0].set_value(1).run()
    assert "Alternatives to “Product 20”" not in subheaders_of(app)


def test_existing_customer_mode_is_unchanged(app):
    app.run()
    POSTS.clear()
    app.sidebar.radio[0].set_value("Existing customer").run()
    assert subheaders_of(app) == [
        "Purchase history (3)",
        "Top picks for you",
        "Recommended for you",
        "Frequently bought together",
        "Similar products",
    ]
    for button in app.button:
        assert not button.key.startswith(("add-", "similar-"))
    assert POSTS == []
