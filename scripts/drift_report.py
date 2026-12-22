"""Drift between two serving periods: recommended categories, reranker scores, purchases.

The trained models are frozen (SASRec checkpoint and reranker of the cutoff) while the features
are refreshed, as in production: reference = serving at the cutoff (users of the next
`window_days`), current = serving `window_days` later. Neither period was used for training.
Writes results/<category>/drift.json, which the API exposes as Prometheus gauges.
"""

import json
from datetime import timedelta
from typing import Any

import polars as pl

from shoprec.config import category_parser, load_params, load_settings
from shoprec.features.candidates import FEATURES
from shoprec.features.frames import candidates_at
from shoprec.models.embeddings import load_embeddings
from shoprec.models.reranker import load_booster
from shoprec.monitoring.drift import category_drift, score_drift
from shoprec.pipeline import load_tables
from shoprec.tracking import init_run
from shoprec.utils import get_logger, set_seed

LOGGER = get_logger("drift_report")


def top_k_rows(frame: pl.DataFrame, booster: Any, k: int) -> pl.DataFrame:
    """Top-k candidates per user with their reranker score."""
    scores = booster.predict(
        frame.select(FEATURES).to_numpy(), num_iteration=booster.best_iteration
    )
    scored = frame.select("user_id", "item_id").with_columns(pl.Series("score", scores))
    return (
        scored.sort(["user_id", "score"], descending=[False, True])
        .group_by("user_id", maintain_order=True)
        .head(k)
    )


def categories_of(items: list[str], categories: dict[str, str]) -> list[str]:
    """Derived category of each item."""
    names: list[str] = []
    for item in items:
        names.append(categories.get(item, "unknown"))
    return names


def main() -> None:
    """Compute PSI/JS/KS between the two periods and save the report."""
    args = category_parser(__doc__).parse_args()
    settings = load_settings(category=args.category)
    params = load_params(settings.params_path, settings.category)
    set_seed(settings.seed)
    k = params["eval"]["k"]
    booster = load_booster(settings.category_models_dir / "reranker" / "model.txt")
    table = pl.read_parquet(settings.category_models_dir / "categories.parquet")
    categories: dict[str, str] = {}
    for item_id, name in table.select("item_id", "category").iter_rows():
        categories[item_id] = name
    tables = load_tables(settings)
    embeddings = load_embeddings(settings.category_models_dir / "embeddings")
    window = timedelta(days=params["monitoring"]["window_days"])
    later = settings.cutoff + window
    ref_context, _, ref_frame = candidates_at(
        settings, params, tables, embeddings, settings.cutoff, later, "sasrec_full.pt"
    )
    cur_context, _, cur_frame = candidates_at(
        settings, params, tables, embeddings, later, None, "sasrec_full.pt"
    )
    reference = top_k_rows(ref_frame, booster, k)
    current = top_k_rows(cur_frame, booster, k)
    bins = params["monitoring"]["score_bins"]
    dimensions = {
        "recommended_category": category_drift(
            categories_of(reference["item_id"].to_list(), categories),
            categories_of(current["item_id"].to_list(), categories),
        ),
        "recommendation_score": score_drift(
            reference["score"].to_list(), current["score"].to_list(), bins
        ),
        "purchased_category": category_drift(
            categories_of(ref_context.split.test["item_id"].to_list(), categories),
            categories_of(cur_context.split.test["item_id"].to_list(), categories),
        ),
    }
    alert = params["monitoring"]["psi_alert"]
    for name, values in dimensions.items():
        for key, value in values.items():
            values[key] = float(value)
        values["alert"] = bool(values["psi"] > alert)
        LOGGER.info("%s: %s", name, values)
    report = {
        "category": settings.category,
        "reference_users": len(ref_context.users),
        "current_users": len(cur_context.users),
        "reference_cutoff": str(ref_context.cutoff.date()),
        "current_cutoff": str(cur_context.cutoff.date()),
        "psi_alert": alert,
        "dimensions": dimensions,
    }
    (settings.results_dir / "drift.json").write_text(json.dumps(report, indent=2) + "\n")
    run = init_run(
        settings, job_type="monitoring", name="drift_report", config={"psi_alert": alert}
    )
    for name, values in dimensions.items():
        for key, value in values.items():
            run.summary[f"{name}/{key}"] = value
    run.finish()


if __name__ == "__main__":
    main()
