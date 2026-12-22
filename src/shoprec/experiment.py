"""Evaluate a recommender, log it to W&B and store its metrics for the README table."""

import time
from typing import Any

from shoprec.config import PROJECT_ROOT, Settings
from shoprec.evaluation.protocol import Recommender, evaluate_model
from shoprec.pipeline import Context
from shoprec.results import load_results, save_result, update_readme
from shoprec.tracking import init_run
from shoprec.utils import get_logger

LOGGER = get_logger(__name__)
README_PATH = PROJECT_ROOT / "README.md"


def run_experiment(
    settings: Settings,
    context: Context,
    model: Recommender,
    key: str,
    step: int,
    label: str,
    params: dict[str, Any],
    k: int,
) -> dict[str, float]:
    """Score `model` on the shared split, log the run and refresh the category's README table."""
    started = time.perf_counter()
    metrics, _ = evaluate_model(model, context.users, context.train_items, context.catalog_size, k)
    metrics["eval_seconds"] = time.perf_counter() - started
    run = init_run(
        settings, job_type="evaluate", name=key, config={"step": step, "model": label, **params}
    )
    run.log(metrics)
    run.summary.update(metrics)
    run.finish()
    save_result(settings.metrics_path, key, step, label, metrics, params)
    update_readme(README_PATH, load_results(settings.metrics_path), settings.category)
    LOGGER.info("%s: %s", key, _format(metrics, k))
    return metrics


def _format(metrics: dict[str, float], k: int) -> str:
    """Compact one-line summary of the main metrics."""
    return (
        f"recall@{k}={metrics[f'recall@{k}']:.4f} ndcg@{k}={metrics[f'ndcg@{k}']:.4f} "
        f"coverage={metrics[f'coverage@{k}']:.4f} new_recall={metrics[f'new_recall@{k}']:.4f}"
    )
