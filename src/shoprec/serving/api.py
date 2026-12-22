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

from shoprec.config import category_label
from shoprec.serving.service import RecommenderService

BLOCKS = ("for-you", "bought-together", "similar", "final")


def _payload(
    category: str, user_id: str, block: str, recommendations: list[Any], started: float
) -> dict[str, Any]:
    """JSON body shared by every recommendation endpoint."""
    items: list[dict[str, Any]] = []
    for recommendation in recommendations:
        items.append(asdict(recommendation))
    return {
        "category": category,
        "user_id": user_id,
        "block": block,
        "items": items,
        "latency_ms": round((time.perf_counter() - started) * 1000, 2),
    }


def create_app(
    loaders: dict[str, Callable[[], RecommenderService]],
    default_k: int,
    default_category: str | None = None,
    drift_paths: dict[str, Path] | None = None,
) -> FastAPI:
    """Build the app; each loader creates the service of one category once at startup."""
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
            rows.append({"name": name, "label": category_label(name), **service(name).info()})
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
    for category in settings.categories:
        current = settings.for_category(category)
        loaders[category] = make_loader(current, load_params(current.params_path, category), qdrant)
        drift_paths[category] = current.results_dir / "drift.json"

    return create_app(loaders, settings.top_k, settings.category, drift_paths)


def make_loader(settings: Any, params: dict[str, Any], qdrant: Any) -> Callable[[], Any]:
    """Deferred loading of one category's service."""
    from shoprec.serving.service import load_service

    def loader() -> RecommenderService:
        """Load every component of the category; Qdrant is optional (exact search fallback)."""
        return load_service(settings, params, qdrant)

    return loader
