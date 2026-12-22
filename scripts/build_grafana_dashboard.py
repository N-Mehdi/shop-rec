"""Generate the provisioned Grafana dashboard (docker/grafana/dashboards/shoprec.json)."""

import json
from typing import Any

from shoprec.config import PROJECT_ROOT

OUTPUT = PROJECT_ROOT / "docker" / "grafana" / "dashboards" / "shoprec.json"
DATASOURCE = {"type": "prometheus", "uid": "prometheus"}


def panel(
    panel_id: int,
    title: str,
    kind: str,
    targets: list[tuple[str, str]],
    grid: tuple,
    unit: str = "short",
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """One Grafana panel with Prometheus queries given as (expr, legend) pairs."""
    queries: list[dict[str, Any]] = []
    for index, (expr, legend) in enumerate(targets):
        queries.append(
            {
                "datasource": DATASOURCE,
                "expr": expr,
                "legendFormat": legend,
                "refId": chr(ord("A") + index),
            }
        )
    x, y, w, h = grid
    body = {
        "id": panel_id,
        "title": title,
        "type": kind,
        "datasource": DATASOURCE,
        "gridPos": {"x": x, "y": y, "w": w, "h": h},
        "targets": queries,
        "fieldConfig": {"defaults": {"unit": unit}, "overrides": []},
        "options": {},
    }
    if extra:
        body.update(extra)
    return body


def drift_thresholds() -> dict[str, Any]:
    """Green below 0.1, orange up to 0.2, red above (usual PSI reading)."""
    steps = [
        {"color": "green", "value": None},
        {"color": "orange", "value": 0.1},
        {"color": "red", "value": 0.2},
    ]
    return {
        "fieldConfig": {
            "defaults": {
                "unit": "short",
                "decimals": 3,
                "thresholds": {"mode": "absolute", "steps": steps},
            },
            "overrides": [],
        }
    }


def shop_variable() -> dict[str, Any]:
    """Dashboard variable listing the shops (Amazon categories) seen by Prometheus."""
    query = "label_values(shop)"
    return {
        "name": "shop",
        "label": "Shop",
        "type": "query",
        "datasource": {"type": "prometheus", "uid": "prometheus"},
        "query": {"query": query, "refId": "shop"},
        "definition": query,
        "refresh": 2,
        "multi": True,
        "includeAll": True,
        "current": {"selected": True, "text": "All", "value": "$__all"},
    }


def dashboard() -> dict[str, Any]:
    """Traffic, latency, errors, what is recommended in each shop (category), and drift."""
    route = 'route=~"/recommendations.*"'
    shop = 'shop=~"$shop"'
    panels = [
        panel(
            1,
            "Requests per second by route",
            "timeseries",
            [("sum by (route) (rate(shoprec_http_requests_total[1m]))", "{{route}}")],
            (0, 0, 12, 8),
            "reqps",
        ),
        panel(
            2,
            "Latency p50 / p95 by route",
            "timeseries",
            [
                (
                    "histogram_quantile(0.5, sum by (le, route) "
                    "(rate(shoprec_http_request_duration_seconds_bucket[5m])))",
                    "p50 {{route}}",
                ),
                (
                    "histogram_quantile(0.95, sum by (le, route) "
                    "(rate(shoprec_http_request_duration_seconds_bucket[5m])))",
                    "p95 {{route}}",
                ),
            ],
            (12, 0, 12, 8),
            "s",
        ),
        panel(
            3,
            "Error rate (5xx)",
            "stat",
            [
                (
                    "sum(rate(shoprec_http_errors_total[5m])) / "
                    "clamp_min(sum(rate(shoprec_http_requests_total[5m])), 1e-9)",
                    "errors",
                ),
            ],
            (0, 8, 6, 6),
            "percentunit",
        ),
        panel(
            4,
            "Recommendation requests (last hour)",
            "stat",
            [(f"sum(increase(shoprec_http_requests_total{{{route}}}[1h]))", "requests")],
            (6, 8, 6, 6),
        ),
        panel(
            5,
            "Share of new products recommended",
            "timeseries",
            [
                (
                    "sum by (shop, block) "
                    f"(rate(shoprec_recommended_new_items_total{{{shop}}}[5m])) / "
                    f"sum by (shop, block) (rate(shoprec_recommended_items_total{{{shop}}}[5m]))",
                    "{{shop}} · {{block}}",
                ),
            ],
            (12, 8, 12, 6),
            "percentunit",
        ),
        panel(
            6,
            "Recommended product categories (last 15 min)",
            "barchart",
            [
                (
                    "sort_desc(sum by (shop, category) "
                    f"(increase(shoprec_recommended_items_total{{{shop}}}[15m])))",
                    "{{shop}} · {{category}}",
                ),
            ],
            (0, 14, 12, 10),
            "short",
            {
                "options": {"orientation": "horizontal", "xField": "category"},
                "transformations": [{"id": "reduce", "options": {"reducers": ["lastNotNull"]}}],
            },
        ),
        panel(
            7,
            "Median recommendation score by block",
            "timeseries",
            [
                (
                    "histogram_quantile(0.5, sum by (le, shop, block) "
                    f"(rate(shoprec_recommendation_score_bucket{{{shop}}}[5m])))",
                    "{{shop}} · {{block}}",
                ),
            ],
            (12, 14, 12, 10),
        ),
        panel(
            8,
            "Drift between two periods (PSI, offline report)",
            "bargauge",
            [(f"shoprec_drift_psi{{{shop}}}", "{{shop}} · {{dimension}}")],
            (0, 24, 24, 6),
            "short",
            drift_thresholds(),
        ),
    ]
    return {
        "uid": "shoprec",
        "title": "shop-rec · API & recommendations",
        "editable": True,
        "schemaVersion": 39,
        "version": 1,
        "refresh": "10s",
        "tags": ["shop-rec"],
        "time": {"from": "now-30m", "to": "now"},
        "templating": {"list": [shop_variable()]},
        "panels": panels,
    }


def main() -> None:
    """Write the dashboard JSON."""
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(dashboard(), indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
