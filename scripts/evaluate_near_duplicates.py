"""Choose the near-duplicate threshold of the shopping mode on validation, then measure it on test.

Customer histories stand in for baskets: each block ranks `overfetch * k` products with the same
service code as the API, the near-duplicate filter keeps the first k, and the lists are scored
against the purchases of the following period. The threshold is selected on the validation window
with the blocks of params.toml [shopping].selection_blocks (the reranker is trained on that window,
so "final" is only scored on test); the test period scores the selected threshold once, which
must then be the value of [shopping] near_duplicate_threshold (a warning says when it is not).
"""

import gc
import json
from typing import Any

import polars as pl

from shoprec.config import category_parser, load_params, load_settings
from shoprec.evaluation.protocol import evaluate_lists
from shoprec.models.embeddings import load_embeddings
from shoprec.models.near_duplicates import NO_FILTER, NearDuplicateFilter, choose_threshold
from shoprec.models.reranker import load_booster
from shoprec.pipeline import Context, load_context, load_tables, load_validation_context
from shoprec.serving.service import RecommenderService
from shoprec.system import build_sources
from shoprec.tracking import init_run
from shoprec.utils import get_logger

LOGGER = get_logger("evaluate_near_duplicates")


def load_categories(path: Any) -> dict[str, str]:
    """Product category of every item (metadata paths, see scripts/build_categories.py)."""
    categories: dict[str, str] = {}
    for item_id, name in pl.read_parquet(path).select("item_id", "category").iter_rows():
        categories[item_id] = name
    return categories


def service_at(
    settings: Any, params: dict, tables: tuple, embeddings: Any, context: Context, phase: str
) -> RecommenderService:
    """Service fitted before the context's cutoff (validation or test models)."""
    interactions, items = tables
    checkpoint = "sasrec_val.pt" if phase == "validation" else "sasrec_full.pt"
    models_dir = settings.category_models_dir
    sources = build_sources(
        interactions,
        items,
        embeddings,
        context.cutoff,
        params,
        models_dir / "sasrec" / checkpoint,
        settings.device,
        settings.metrics_path,
    )
    booster = None if phase == "validation" else load_booster(models_dir / "reranker" / "model.txt")
    return RecommenderService(
        sources,
        items,
        {},
        booster,
        params["reranker"]["candidates_per_source"],
        params["similar"]["history_items"],
    )


def ranked_lists(
    service: RecommenderService, users: list, blocks: list[str], depth: int
) -> dict[str, dict[str, list[str]]]:
    """Unfiltered ranking of depth `depth` of each block for every user (API code path)."""
    methods = service.basket_blocks()
    lists: dict[str, dict[str, list[str]]] = {}
    for block in blocks:
        lists[block] = {}
    for position, user in enumerate(users):
        for block in blocks:
            ids: list[str] = []
            for recommendation in methods[block](user, depth):
                ids.append(recommendation.item_id)
            lists[block][user.user_id] = ids
        if (position + 1) % 5000 == 0:
            LOGGER.info("ranked %d / %d users", position + 1, len(users))
    return lists


def filtered_lists(
    ranked: dict[str, list[str]],
    users: list,
    near_duplicates: NearDuplicateFilter | None,
    fallback: list[str],
    k: int,
) -> dict[str, list[str]]:
    """Top k of each user's ranking after the filter (no filter: plain top k)."""
    lists: dict[str, list[str]] = {}
    for user in users:
        if near_duplicates is None:
            lists[user.user_id] = ranked[user.user_id][:k]
        else:
            lists[user.user_id] = near_duplicates.select(
                user.history, ranked[user.user_id], fallback, k
            )
    return lists


def changed_slots(reference: dict[str, list[str]], lists: dict[str, list[str]]) -> float:
    """Mean number of top-k products replaced by the filter, per user."""
    replaced = 0
    for user_id, items in reference.items():
        kept = set(lists[user_id])
        for item_id in items:
            if item_id not in kept:
                replaced += 1
    return replaced / max(len(reference), 1)


def score_thresholds(
    service: RecommenderService,
    context: Context,
    ranked: dict[str, dict[str, list[str]]],
    base: NearDuplicateFilter,
    thresholds: list[Any],
    k: int,
) -> list[dict[str, Any]]:
    """nDCG@k, Recall@k and replaced slots of every block for each threshold (or no filter)."""
    fallback = service.sources.popularity.ranking
    rows: list[dict[str, Any]] = []
    for block, block_ranked in ranked.items():
        reference = filtered_lists(block_ranked, context.users, None, fallback, k)
        for threshold in thresholds:
            near = None if threshold == NO_FILTER else base.with_threshold(threshold)
            lists = filtered_lists(block_ranked, context.users, near, fallback, k)
            metrics = evaluate_lists(
                context.users, lists, context.train_items, context.catalog_size, k
            )
            rows.append(
                {
                    "block": block,
                    "threshold": threshold,
                    f"ndcg@{k}": metrics[f"ndcg@{k}"],
                    f"recall@{k}": metrics[f"recall@{k}"],
                    "replaced_per_user": changed_slots(reference, lists),
                }
            )
    return rows


def log_rows(phase: str, rows: list[dict], k: int) -> None:
    """Print one line per block and threshold."""
    for row in rows:
        LOGGER.info(
            "%-10s %-16s threshold=%-5s nDCG@%d=%.4f Recall@%d=%.4f replaced/user=%.2f",
            phase,
            row["block"],
            row["threshold"],
            k,
            row[f"ndcg@{k}"],
            k,
            row[f"recall@{k}"],
            row["replaced_per_user"],
        )


def main() -> None:
    """Validation grid, threshold choice, then one test measurement with and without the filter."""
    args = category_parser(__doc__).parse_args()
    settings = load_settings(category=args.category)
    params = load_params(settings.params_path, settings.category)
    shopping = params["shopping"]
    k = params["eval"]["k"]
    depth = k * shopping["overfetch"]
    tables = load_tables(settings)
    embeddings = load_embeddings(settings.category_models_dir / "embeddings")
    categories = load_categories(settings.category_models_dir / "categories.parquet")

    validation = load_validation_context(settings, params)
    service = service_at(settings, params, tables, embeddings, validation, "validation")
    index = service.sources.similar.index
    base = NearDuplicateFilter(
        index.vectors, index.row, categories, 1.0, shopping["ignored_categories"]
    )
    ranked = ranked_lists(service, validation.users, shopping["selection_blocks"], depth)
    grid: list[Any] = [NO_FILTER]
    for threshold in shopping["threshold_grid"]:
        grid.append(threshold)
    validation_rows = score_thresholds(service, validation, ranked, base, grid, k)
    log_rows("validation", validation_rows, k)
    selected = choose_threshold(validation_rows, shopping, k)
    configured = shopping["near_duplicate_threshold"]
    LOGGER.info("selected threshold on validation: %s (configured: %s)", selected, configured)
    if selected != configured:
        LOGGER.warning("set [shopping] near_duplicate_threshold = %s in params.toml", selected)
    del service, ranked
    gc.collect()

    test = load_context(settings, params)
    service = service_at(settings, params, tables, embeddings, test, "test")
    blocks = list(service.basket_blocks())
    ranked = ranked_lists(service, test.users, blocks, depth)
    test_rows = score_thresholds(service, test, ranked, base, [NO_FILTER, selected], k)
    log_rows("test", test_rows, k)
    report = {
        "category": settings.category,
        "k": k,
        "selected_threshold": selected,
        "configured_threshold": configured,
        "validation_users": len(validation.users),
        "test_users": len(test.users),
        "validation": validation_rows,
        "test": test_rows,
    }
    path = settings.results_dir / "near_duplicates.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    import wandb

    config = {"selected_threshold": selected, "configured_threshold": configured, **shopping}
    run = init_run(settings, job_type="evaluation", name="near_duplicates", config=config)
    for phase, rows in (("validation", validation_rows), ("test", test_rows)):
        columns = list(rows[0])
        data: list[list[Any]] = []
        for row in rows:
            values: list[Any] = []
            for column in columns:
                values.append(str(row[column]) if column == "threshold" else row[column])
            data.append(values)
        run.log({f"{phase}_near_duplicates": wandb.Table(columns=columns, data=data)})
    run.finish()


if __name__ == "__main__":
    main()
