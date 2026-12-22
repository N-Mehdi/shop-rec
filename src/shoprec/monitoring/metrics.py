"""Prometheus metrics: request count, latency, errors, and what gets recommended in each shop."""

import time
from typing import Any

from fastapi import FastAPI, Request
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

REQUESTS = Counter("shoprec_http_requests_total", "HTTP requests", ["method", "route", "status"])
ERRORS = Counter("shoprec_http_errors_total", "HTTP responses with status >= 500", ["route"])
LATENCY = Histogram(
    "shoprec_http_request_duration_seconds",
    "Request latency",
    ["route"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
)
RECOMMENDED = Counter(
    "shoprec_recommended_items_total",
    "Recommended items per shop (Amazon category), block and product category",
    ["shop", "block", "category"],
)
NEW_ITEMS = Counter(
    "shoprec_recommended_new_items_total", "Recommended new products", ["shop", "block"]
)
SCORES = Histogram(
    "shoprec_recommendation_score",
    "Scores of recommended items",
    ["shop", "block"],
    buckets=(-5.0, -2.0, -1.0, 0.0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 2.0, 5.0, 10.0, 50.0),
)
DRIFT = Gauge(
    "shoprec_drift_psi", "Population stability index between two periods", ["shop", "dimension"]
)


def route_of(request: Request) -> str:
    """Route template (e.g. /recommendations/{user_id}/{block}) to keep label cardinality low."""
    route = request.scope.get("route")
    return getattr(route, "path", "unmatched")


def instrument(app: FastAPI) -> None:
    """Add a middleware that records count, latency and errors of every request."""

    @app.middleware("http")
    async def observe(request: Request, call_next: Any) -> Any:
        """Time the request and record its outcome."""
        started = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            route = route_of(request)
            if route != "/metrics":
                LATENCY.labels(route).observe(time.perf_counter() - started)
                REQUESTS.labels(request.method, route, str(status)).inc()
                if status >= 500:
                    ERRORS.labels(route).inc()


def record_recommendations(shop: str, block: str, recommendations: list[Any], service: Any) -> None:
    """Count recommended product categories and new products, and observe scores."""
    categories = getattr(service, "categories", {})
    for recommendation in recommendations:
        category = categories.get(recommendation.item_id, "unknown")
        RECOMMENDED.labels(shop, block, category).inc()
        if recommendation.is_new:
            NEW_ITEMS.labels(shop, block).inc()
        if recommendation.score is not None:
            SCORES.labels(shop, block).observe(recommendation.score)


def set_drift(shop: str, report: dict[str, Any]) -> None:
    """Expose the PSI values of a shop's latest drift report as gauges."""
    for dimension, values in report.get("dimensions", {}).items():
        DRIFT.labels(shop, dimension).set(values["psi"])


def metrics_response() -> tuple[bytes, str]:
    """Body and content type of the /metrics endpoint."""
    return generate_latest(), CONTENT_TYPE_LATEST
