"""FastAPI app: the shop blocks of every loaded category, the final list and Prometheus metrics.

Every endpoint takes a `category` query parameter (default AMAZON_CATEGORY); the categories
served are those of AMAZON_CATEGORIES.
"""

import json
import os
import time
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request, Response
from pydantic import BaseModel, Field

from shoprec.config import category_label
from shoprec.serving.service import RecommenderService

BLOCKS = ("for-you", "bought-together", "similar", "final")


class BasketRequest(BaseModel):
    """Body of /recommendations/session: a basket treated as a customer history."""

    category: str | None = Field(None, description="served category (default AMAZON_CATEGORY)")
    items: list[str] = Field(default_factory=list, description="item ids, oldest first")
    k: int | None = Field(None, ge=1, le=100, description="products per block (default TOP_K)")


def _items(recommendations: list[Any]) -> list[dict[str, Any]]:
    """Recommendations as JSON objects."""
    items: list[dict[str, Any]] = []
    for recommendation in recommendations:
        items.append(asdict(recommendation))
    return items


def _payload(
    category: str, user_id: str, block: str, recommendations: list[Any], started: float
) -> dict[str, Any]:
    """JSON body shared by every recommendation endpoint."""
    return {
        "category": category,
        "user_id": user_id,
        "block": block,
        "items": _items(recommendations),
        "latency_ms": round((time.perf_counter() - started) * 1000, 2),
    }


def create_app(
    loaders: dict[str, Callable[[], RecommenderService]],
    default_k: int,
    serving: dict[str, int],
    default_category: str | None = None,
    drift_paths: dict[str, Path] | None = None,
) -> FastAPI:
    """Build the app; each loader creates the service of one category once at startup.

    `serving` holds the [serving] table of params.toml (basket and search limits).
    """
    from shoprec.monitoring.metrics import (
        instrument,
        metrics_response,
        record_recommendations,
        set_drift,
    )

    if not loaders:
        raise ValueError("at least one category must be served")
    names = list(loaders)
    fallback_category = default_category if default_category in loaders else names[0]
    state: dict[str, RecommenderService] = {}

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> Any:
        """Load the models of every category before serving requests."""
        for name, loader in loaders.items():
            state[name] = loader()
        for name, path in (drift_paths or {}).items():
            if path.exists():
                set_drift(name, json.loads(path.read_text()))
        yield

    app = FastAPI(title="shop-rec", version="0.2.0", lifespan=lifespan)
    instrument(app)

    def service(category: str) -> RecommenderService:
        """The loaded service of a category (404 when it is not served)."""
        if category not in loaders:
            raise HTTPException(status_code=404, detail=f"category must be one of {names}")
        return state[category]

    def category_query() -> Any:
        """Shared `category` query parameter."""
        return Query(fallback_category, description=f"one of {names}")

    @app.get("/health")
    def health() -> dict[str, Any]:
        """Liveness and readiness (ready once every category is loaded)."""
        return {"status": "ok", "ready": len(state) == len(loaders), "categories": names}

    @app.get("/metrics")
    def metrics() -> Response:
        """Prometheus exposition format."""
        body, content_type = metrics_response()
        return Response(content=body, media_type=content_type)

    @app.get("/categories")
    def categories() -> list[dict[str, Any]]:
        """Served categories with their display name and size; the default one comes first."""
        ordered = [fallback_category]
        for name in names:
            if name != fallback_category:
                ordered.append(name)
        rows: list[dict[str, Any]] = []
        for name in ordered:
            row = {"name": name, "label": category_label(name), **service(name).info()}
            row["max_basket_items"] = serving["max_basket_items"]
            rows.append(row)
        return rows

    @app.get("/users")
    def users(
        limit: int = Query(50, ge=1, le=500),
        min_history: int = Query(3, ge=1),
        category: str = category_query(),
    ) -> list[dict]:
        """Demo users with enough purchases to show meaningful recommendations."""
        return service(category).sample_users(limit, min_history)

    @app.get("/users/{user_id}/history")
    def history(user_id: str, category: str = category_query()) -> dict[str, Any]:
        """Purchases of a user before the cutoff."""
        rows = service(category).history(user_id)
        if not rows:
            raise HTTPException(status_code=404, detail="unknown user or empty history")
        return {"category": category, "user_id": user_id, "items": rows}

    @app.get("/items/search")
    def search(
        q: str = Query("", max_length=200, description="words of the title, any case"),
        limit: int = Query(serving["search_limit"], ge=1, le=serving["max_search_limit"]),
        category: str = category_query(),
    ) -> dict[str, Any]:
        """Products whose title contains every word, best match then recent popularity."""
        started = time.perf_counter()
        found = service(category).search(q, limit)
        return {
            "category": category,
            "query": q,
            "items": _items(found),
            "latency_ms": round((time.perf_counter() - started) * 1000, 2),
        }

    @app.get("/items/{item_id}")
    def item(item_id: str, category: str = category_query()) -> dict[str, Any]:
        """Catalog fields of one product."""
        shop = service(category)
        if item_id not in shop.catalog:
            raise HTTPException(status_code=404, detail="unknown item")
        return asdict(shop.describe(item_id, None))

    @app.get("/items/{item_id}/similar")
    def item_similar(
        item_id: str,
        k: int = Query(default_k, ge=1, le=100),
        category: str = category_query(),
    ) -> dict[str, Any]:
        """Products similar to one product (Qdrant)."""
        started = time.perf_counter()
        found = service(category).similar_item(item_id, k)
        return _payload(category, "", "item-similar", found, started)

    @app.get("/items/{item_id}/bought-together")
    def item_bought_together(
        item_id: str,
        k: int = Query(default_k, ge=1, le=100),
        category: str = category_query(),
    ) -> dict[str, Any]:
        """Products frequently bought with one product."""
        started = time.perf_counter()
        found = service(category).bought_together_item(item_id, k)
        return _payload(category, "", "item-bought-together", found, started)

    @app.post("/recommendations/session")
    def session(basket: BasketRequest) -> dict[str, Any]:
        """Basket blocks in display order (for-you, bought-together, final), near duplicates out."""
        category = basket.category or fallback_category
        shop = service(category)
        limit = serving["max_basket_items"]
        if len(basket.items) > limit:
            raise HTTPException(status_code=422, detail=f"a basket holds at most {limit} items")
        unknown = shop.unknown_items(basket.items)
        if unknown:
            detail = {"error": "unknown item ids", "category": category, "item_ids": unknown}
            raise HTTPException(status_code=404, detail=detail)
        started = time.perf_counter()
        blocks = shop.basket(basket.items, basket.k or default_k)
        payload: dict[str, Any] = {}
        for name, recommendations in blocks.items():
            record_recommendations(category, f"session-{name}", recommendations, shop)
            payload[name] = _items(recommendations)
        return {
            "category": category,
            "items": shop.basket_user(basket.items).history,
            "blocks": payload,
            "latency_ms": round((time.perf_counter() - started) * 1000, 2),
        }

    @app.get("/recommendations/{user_id}/{block}")
    def block(
        user_id: str,
        block: str,
        request: Request,
        k: int = Query(default_k, ge=1, le=100),
        category: str = category_query(),
    ) -> dict[str, Any]:
        """One recommendation block for a user: for-you, bought-together, similar or final."""
        shop = service(category)
        handlers = {
            "for-you": shop.for_you,
            "bought-together": shop.bought_together,
            "similar": shop.similar,
            "final": shop.final,
        }
        if block not in handlers:
            raise HTTPException(status_code=404, detail=f"block must be one of {BLOCKS}")
        started = time.perf_counter()
        recommendations = handlers[block](user_id, k)
        record_recommendations(category, block, recommendations, shop)
        return _payload(category, user_id, block, recommendations, started)

    @app.get("/recommendations/{user_id}")
    def final(
        user_id: str,
        request: Request,
        k: int = Query(default_k, ge=1, le=100),
        category: str = category_query(),
    ) -> dict[str, Any]:
        """Final reranked recommendation (alias of the `final` block)."""
        return block(user_id, "final", request, k, category)

    return app


def build_app() -> FastAPI:
    """App wired to the real data, models and Qdrant for AMAZON_CATEGORIES (uvicorn entry)."""
    from shoprec.config import load_params, load_settings
    from shoprec.serving.vector_store import connect

    settings = load_settings()
    qdrant = None
    if os.environ.get("USE_QDRANT", "1") == "1":
        qdrant = connect(settings.qdrant_url)
    loaders: dict[str, Callable[[], RecommenderService]] = {}
    drift_paths: dict[str, Path] = {}
    serving = load_params(settings.params_path, settings.category)["serving"]
    for category in settings.categories:
        current = settings.for_category(category)
        loaders[category] = make_loader(current, load_params(current.params_path, category), qdrant)
        drift_paths[category] = current.results_dir / "drift.json"

    return create_app(loaders, settings.top_k, serving, settings.category, drift_paths)


def make_loader(settings: Any, params: dict[str, Any], qdrant: Any) -> Callable[[], Any]:
    """Deferred loading of one category's service."""
    from shoprec.serving.service import load_service

    def loader() -> RecommenderService:
        """Load every component of the category; Qdrant is optional (exact search fallback)."""
        return load_service(settings, params, qdrant)

    return loader
