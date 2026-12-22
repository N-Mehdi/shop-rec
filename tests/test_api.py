import pytest
from fastapi.testclient import TestClient

from shoprec.data.split import build_eval_users, temporal_split
from shoprec.features.candidates import FEATURES, CandidateBuilder
from shoprec.models.reranker import train_reranker
from shoprec.serving.api import create_app
from shoprec.serving.service import RecommenderService, histories_before, near_duplicate_filter
from shoprec.system import build_sources
from tests import tiny_world as world


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    results = tmp_path_factory.mktemp("results") / "metrics.json"
    world.write_results(results)
    interactions = world.interactions_table()
    items = world.items_table()
    emb = world.embeddings()
    params = world.params()
    fit_sources = build_sources(
        interactions, items, emb, world.FIT_CUTOFF, params, None, "cpu", results
    )
    users = build_eval_users(temporal_split(interactions, world.FIT_CUTOFF, world.CUTOFF))
    frame = CandidateBuilder(fit_sources, 10, 3).build(users, with_labels=True)
    booster = train_reranker(frame, FEATURES, params["reranker"], seed=0, k=5)
    sources = build_sources(interactions, items, emb, world.CUTOFF, params, None, "cpu", results)
    histories = histories_before(interactions, world.CUTOFF)
    loaders = {}
    for name in CATEGORIES:
        loaders[name] = make_service_loader(sources, items, histories, booster, name)
    drift = tmp_path_factory.mktemp("drift") / "drift.json"
    drift.write_text('{"dimensions": {"recommended_category": {"psi": 0.5}}}')
    app = create_app(
        loaders,
        default_k=5,
        serving=SERVING,
        default_category="Video_Games",
        drift_paths={"Toys_and_Games": drift},
    )
    with TestClient(app) as test_client:
        yield test_client


CATEGORIES = ("Toys_and_Games", "Video_Games")
SERVING = {"max_basket_items": 6, "search_limit": 5, "max_search_limit": 20}


FILTERED = "Toys_and_Games"  # served with the near-duplicate filter, Video_Games without
SHOPPING = {"near_duplicate_threshold": 0.6, "ignored_categories": ["Other"], "overfetch": 3}


def tiny_categories():
    categories = {}
    for index in range(world.N_ITEMS):
        categories[f"i{index}"] = f"Type {index // 10}"
    return categories


def make_service_loader(sources, items, histories, booster, name):
    def loader():
        categories = tiny_categories()
        near = None
        if name == FILTERED:
            near = near_duplicate_filter(SHOPPING, sources.similar.index, categories)
        return RecommenderService(
            sources,
            items,
            histories,
            booster,
            per_source=10,
            history_items=3,
            categories=categories,
            name=name,
            near_duplicates=near,
            overfetch=SHOPPING["overfetch"],
        )

    return loader


def test_health(client):
    body = client.get("/health").json()
    assert body == {"status": "ok", "ready": True, "categories": list(CATEGORIES)}


def test_categories_list_the_default_first_with_their_size(client):
    rows = client.get("/categories").json()
    names = []
    for row in rows:
        names.append(row["name"])
    assert names == ["Video_Games", "Toys_and_Games"]
    assert rows[1]["label"] == "Toys and Games"
    assert rows[0]["items"] == 40 and rows[0]["cutoff"] == "2022-01-01"


def test_category_is_a_parameter_of_every_endpoint(client):
    body = client.get(
        "/recommendations/u1/final", params={"k": 3, "category": "Toys_and_Games"}
    ).json()
    assert body["category"] == "Toys_and_Games" and len(body["items"]) == 3
    assert client.get("/recommendations/u1/final").json()["category"] == "Video_Games"
    unknown = client.get("/recommendations/u1/final", params={"category": "Books"})
    assert unknown.status_code == 404
    assert client.get("/users", params={"category": "Books"}).status_code == 404
    history = client.get("/users/u1/history", params={"category": "Toys_and_Games"}).json()
    assert history["category"] == "Toys_and_Games"


@pytest.mark.parametrize("block", ["for-you", "bought-together", "similar", "final"])
def test_blocks_return_k_unseen_items_with_display_fields(client, block):
    history = client.get("/users/u1/history").json()["items"]
    seen = set()
    for row in history:
        seen.add(row["item_id"])
    body = client.get(f"/recommendations/u1/{block}", params={"k": 4}).json()
    assert body["block"] == block
    assert len(body["items"]) == 4
    for item in body["items"]:
        assert item["item_id"] not in seen
        assert item["title"].startswith("Product")
        assert item["price"] is not None and item["image_url"]


def test_final_alias_and_unknown_user_gets_popular_items(client):
    assert client.get("/recommendations/u1").json()["block"] == "final"
    cold = client.get("/recommendations/nobody/final", params={"k": 3}).json()
    assert len(cold["items"]) == 3


def test_errors_and_item_endpoints(client):
    assert client.get("/recommendations/u1/unknown-block").status_code == 404
    assert client.get("/users/nobody/history").status_code == 404
    assert client.get("/items/missing").status_code == 404
    assert client.get("/items/i3").json()["title"] == "Product 3"
    similar = client.get("/items/i3/similar", params={"k": 3}).json()["items"]
    assert len(similar) == 3
    assert client.get("/recommendations/u1/final", params={"k": 0}).status_code == 422


def test_users_and_metrics(client):
    users = client.get("/users", params={"limit": 5}).json()
    assert len(users) == 5 and users[0]["purchases"] >= users[-1]["purchases"]
    client.get("/recommendations/u2/similar", params={"category": "Toys_and_Games"})
    metrics = client.get("/metrics").text
    assert "shoprec_http_requests_total" in metrics
    assert "shoprec_http_request_duration_seconds_bucket" in metrics
    assert 'shoprec_recommended_items_total{block="similar",category=' in metrics
    assert 'shop="Toys_and_Games"' in metrics
    assert (
        'shoprec_drift_psi{dimension="recommended_category",shop="Toys_and_Games"} 0.5' in metrics
    )
