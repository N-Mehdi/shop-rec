"""Shopping mode: product search and basket recommendations (POST /recommendations/session)."""

import polars as pl
import pytest

from shoprec.data.split import EvalUser
from shoprec.features.candidates import FEATURES
from shoprec.serving.service import (
    RecommenderService,
    near_duplicate_filter,
    search_items,
    search_table,
)
from shoprec.system import build_sources
from tests import tiny_world as world
from tests.test_api import FILTERED, SHOPPING, client, tiny_categories  # noqa: F401

BLOCK_NAMES = ("for-you", "bought-together", "final")  # display order of the shopping mode


def ids(items):
    found = []
    for item in items:
        found.append(item["item_id"])
    return found


def post_basket(client, items, k=5, category=None):  # noqa: F811
    body = {"items": items, "k": k}
    if category:
        body["category"] = category
    return client.post("/recommendations/session", json=body)


def test_search_ranks_by_relevance_then_recent_popularity():
    titles = ["Mario Kart 8", "Super Mario Odyssey", "Mario Party", "Kart racing wheel", "Zelda"]
    titles.append("Kart for Mario fans")
    table = search_table(
        pl.DataFrame({"item_id": ["a", "b", "c", "d", "e", "f"], "title": titles}),
        {"a": 3, "b": 50, "c": 9, "d": 100, "f": 1000},
    )
    assert ids_of(search_items(table, "MARIO", 10)) == ["f", "b", "c", "a"]
    assert ids_of(search_items(table, "mario kart", 10)) == ["a", "f"]  # phrase first
    assert ids_of(search_items(table, "mario kart", 1)) == ["a"]
    assert search_items(table, "ario", 10) == []  # words match from their start only


def ids_of(scored):
    found = []
    for item_id, _ in scored:
        found.append(item_id)
    return found


def test_search_endpoint(client):  # noqa: F811
    body = client.get("/items/search", params={"q": "PRODUCT 1", "limit": 20}).json()
    found = ids(body["items"])
    assert found[0] == "i1" or found[0].startswith("i1")
    for item in body["items"]:
        assert item["title"].lower().startswith("product 1")
    assert len(client.get("/items/search", params={"q": "product"}).json()["items"]) == 5
    assert client.get("/items/search", params={"q": "nothing like it"}).json()["items"] == []
    popular = client.get("/items/search").json()["items"]
    final = post_basket(client, []).json()["blocks"]["final"]
    assert ids(popular) == ids(final)  # no query: the popular products
    assert client.get("/items/search", params={"limit": 21}).status_code == 422
    assert client.get("/items/search", params={"category": "Books"}).status_code == 404


def test_empty_basket_gets_popular_products_in_every_block(client):  # noqa: F811
    body = post_basket(client, [], k=4).json()
    assert body["items"] == [] and body["category"] == "Video_Games"
    assert list(body["blocks"]) == list(BLOCK_NAMES)
    popular = ids(client.get("/items/search", params={"limit": 4}).json()["items"])
    for name in BLOCK_NAMES:
        assert ids(body["blocks"][name]) == popular


@pytest.mark.parametrize("category", ["Video_Games", "Toys_and_Games"])
def test_single_item_basket_returns_k_other_products(client, category):  # noqa: F811
    body = post_basket(client, ["i3"], k=5, category=category).json()
    assert body["category"] == category and body["items"] == ["i3"]
    for name in BLOCK_NAMES:
        found = ids(body["blocks"][name])
        assert len(found) == 5 and "i3" not in found
        assert len(set(found)) == 5


def test_unknown_item_is_a_clear_404(client):  # noqa: F811
    response = post_basket(client, ["i3", "nope", "i4", "nope"])
    assert response.status_code == 404
    detail = response.json()["detail"]
    assert detail["error"] == "unknown item ids" and detail["item_ids"] == ["nope"]
    assert post_basket(client, ["i3"], category="Books").status_code == 404


def test_basket_items_are_never_recommended(client):  # noqa: F811
    basket = ["i0", "i2", "i4", "i11", "i23", "i35"]
    body = post_basket(client, basket, k=30).json()
    for name in BLOCK_NAMES:
        found = ids(body["blocks"][name])
        assert len(found) == (22 if name == "final" else 30)  # final: all 22 candidates
        for item_id in basket:
            assert item_id not in found


def test_recommendations_update_after_adding_or_removing_an_item(client):  # noqa: F811
    first = post_basket(client, ["i1"], k=5).json()["blocks"]
    second = post_basket(client, ["i1", "i25"], k=5).json()["blocks"]
    assert "i25" not in ids(second["final"])
    changed = 0
    for name in BLOCK_NAMES:
        if ids(first[name]) != ids(second[name]):
            changed += 1
    assert changed >= 2
    again = post_basket(client, ["i1"], k=5).json()["blocks"]
    assert again == first  # removing the item restores the previous lists


def test_basket_size_is_limited_and_duplicates_collapse(client):  # noqa: F811
    too_many = []
    for index in range(7):
        too_many.append(f"i{index}")
    response = post_basket(client, too_many)
    assert response.status_code == 422 and "at most 6" in response.json()["detail"]
    body = post_basket(client, ["i1", "i2", "i1"]).json()
    assert body["items"] == ["i1", "i2"]
    assert post_basket(client, ["i1"], k=0).status_code == 422


def test_basket_reuses_the_customer_code_path(client):  # noqa: F811
    history = ids(client.get("/users/u1/history").json()["items"])
    basket = post_basket(client, history, k=5).json()["blocks"]
    for name in ("for-you", "bought-together"):
        customer = client.get(f"/recommendations/u1/{name}", params={"k": 5}).json()["items"]
        assert ids(basket[name]) == ids(customer)


def test_basket_features_use_the_training_definitions(tmp_path):
    results = tmp_path / "metrics.json"
    world.write_results(results)
    interactions = world.interactions_table()
    items = world.items_table()
    sources = build_sources(
        interactions, items, world.embeddings(), world.CUTOFF, world.params(), None, "cpu", results
    )
    shop = RecommenderService(sources, items, {}, None, per_source=10, history_items=3)
    basket = shop.basket_user(["i1", "i6", "i1"])
    assert basket.history == ["i1", "i6"] and basket.history_times == [world.CUTOFF] * 2
    rows = shop.builder.user_rows(basket, None)
    customer = EvalUser("c", ["i1", "i6"], [world.CUTOFF, world.CUTOFF], set())
    reference = shop.builder.user_rows(customer, None)
    assert rows["item_id"] == reference["item_id"] and "i1" not in rows["item_id"]
    for name in FEATURES:
        assert rows[name] == pytest.approx(reference[name], nan_ok=True)
    assert set(rows["user_history_len"]) == {2.0}
    assert set(rows["user_last_purchase_days"]) == {0.0}


def test_session_metrics_are_labelled(client):  # noqa: F811
    post_basket(client, ["i5"])
    assert 'block="session-final"' in client.get("/metrics").text


def test_session_blocks_come_in_display_order(client):  # noqa: F811
    for category in ("Video_Games", FILTERED):
        body = post_basket(client, ["i3", "i12"], category=category).json()
        assert list(body["blocks"]) == list(BLOCK_NAMES)  # no "similar" block for the basket


def test_near_duplicates_of_the_basket_are_filtered(client):  # noqa: F811
    shop_filter = near_duplicate_filter(SHOPPING, world_index(), tiny_categories())
    groups = shop_filter.basket_groups(["i3"])
    raw = post_basket(client, ["i3"], k=5).json()["blocks"]  # Video_Games: no filter
    filtered = post_basket(client, ["i3"], k=5, category=FILTERED).json()["blocks"]
    duplicates_without_filter = 0
    for name in BLOCK_NAMES:
        for item_id in ids(raw[name]):
            duplicates_without_filter += int(shop_filter.is_near_duplicate(item_id, groups))
        assert len(filtered[name]) == 5 and "i3" not in ids(filtered[name])
        for item_id in ids(filtered[name]):
            assert not shop_filter.is_near_duplicate(item_id, groups)
    assert duplicates_without_filter > 0  # the filter had something to remove


def world_index():
    from shoprec.models.similar import ExactIndex

    emb = world.embeddings()
    return ExactIndex(emb.item_ids, emb.fused(0.75))
