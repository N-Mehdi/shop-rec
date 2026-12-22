import json
import re
from pathlib import Path

from prometheus_client import REGISTRY

import shoprec.monitoring.metrics  # noqa: F401 - registers the metrics

ROOT = Path(__file__).resolve().parents[1]
DASHBOARD = ROOT / "docker" / "grafana" / "dashboards" / "shoprec.json"
SUFFIXES = ("_total", "_bucket", "_count", "_sum")


def _families():
    names = set()
    for family in REGISTRY.collect():
        names.add(family.name)
    return names


def _base(name):
    for suffix in SUFFIXES:
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def test_dashboard_only_queries_metrics_the_api_exports():
    dashboard = json.loads(DASHBOARD.read_text())
    families = _families()
    queried = set()
    for panel in dashboard["panels"]:
        for target in panel["targets"]:
            for name in re.findall(r"shoprec_[a-z_]+", target["expr"]):
                queried.add(name)
    assert queried
    for name in queried:
        assert _base(name) in families or name in families, name


def test_prometheus_scrapes_the_api_service():
    config = (ROOT / "docker" / "prometheus" / "prometheus.yml").read_text()
    assert '"api:8000"' in config and "/metrics" in config
