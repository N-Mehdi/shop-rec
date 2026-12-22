"""Grid search on the validation window (never on the test period)."""

import itertools
from collections.abc import Callable
from typing import Any

from shoprec.config import Settings
from shoprec.evaluation.protocol import Recommender, evaluate_model
from shoprec.pipeline import Context
from shoprec.tracking import init_run
from shoprec.utils import get_logger

LOGGER = get_logger(__name__)


def expand_grid(grid: dict[str, list[Any]]) -> list[dict[str, Any]]:
    """Return every combination of a parameter grid."""
    names = list(grid)
    combos: list[dict[str, Any]] = []
    for values in itertools.product(*grid.values()):
        combos.append(dict(zip(names, values, strict=True)))
    return combos


def grid_search(
    settings: Settings,
    context: Context,
    build: Callable[[dict[str, Any]], Recommender],
    grid: dict[str, list[Any]],
    name: str,
    k: int,
) -> dict[str, Any]:
    """Evaluate each configuration on the validation context and return the best by nDCG@k."""
    run = init_run(settings, job_type="tune", name=f"{name}_tuning", config={"grid": grid})
    best: dict[str, Any] = {}
    best_score = -1.0
    rows: list[list[Any]] = []
    for config in expand_grid(grid):
        metrics, _ = evaluate_model(
            build(config), context.users, context.train_items, context.catalog_size, k
        )
        score = metrics[f"ndcg@{k}"]
        rows.append([str(config), metrics[f"recall@{k}"], score])
        LOGGER.info("%s %s val ndcg@%d=%.4f", name, config, k, score)
        if score > best_score:
            best_score = score
            best = config
    import wandb

    run.log({"validation": wandb.Table(columns=["config", f"recall@{k}", f"ndcg@{k}"], data=rows)})
    run.summary.update({"best_config": str(best), f"best_val_ndcg@{k}": best_score})
    run.finish()
    return best
