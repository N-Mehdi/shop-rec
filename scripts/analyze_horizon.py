"""Score the single models on test windows of growing length (90 days to the full period)."""

import json
from datetime import timedelta
from typing import Any

from shoprec.config import category_parser, load_params, load_settings, resolve_device
from shoprec.evaluation.protocol import evaluate_lists, recommend_all
from shoprec.models.embeddings import load_embeddings
from shoprec.models.sasrec import SasrecRecommender, load_checkpoint
from shoprec.pipeline import build_context, context_at, load_tables
from shoprec.system import build_sources
from shoprec.tracking import init_run
from shoprec.utils import get_logger

LOGGER = get_logger("analyze_horizon")
HORIZONS = [90, 180, 365, None]
MODELS = ["popularity", "cooccurrence", "similar", "sasrec"]


def model_lists(sources: Any, sasrec: SasrecRecommender, users: list, k: int) -> dict[str, dict]:
    """Recommendation lists of every single model (fitted once at the cutoff)."""
    lists: dict[str, dict] = {}
    lists["popularity"] = recommend_all(sources.popularity, users, k)
    lists["cooccurrence"] = recommend_all(sources.cooccurrence, users, k)
    sources.similar.precompute(users)
    lists["similar"] = recommend_all(sources.similar, users, k)
    lists["sasrec"] = sasrec.recommend_batch(users, k)
    return lists


def sampled_users(users: list, lists: dict) -> list:
    """Keep the users that belong to the evaluated sample (those with a recommendation list)."""
    kept: list = []
    for user in users:
        if user.user_id in lists:
            kept.append(user)
    return kept


def main() -> None:
    """Log a table of nDCG@k per horizon and model; lists are fixed, only targets change."""
    args = category_parser(__doc__).parse_args()
    settings = load_settings(category=args.category)
    params = load_params(settings.params_path, settings.category)
    k = params["eval"]["k"]
    device = resolve_device(settings.device)
    tables = load_tables(settings)
    interactions, items = tables
    embeddings = load_embeddings(settings.category_models_dir / "embeddings")
    sources = build_sources(
        interactions,
        items,
        embeddings,
        settings.cutoff,
        params,
        None,
        device,
        settings.metrics_path,
    )
    model, vocab, _ = load_checkpoint(
        settings.category_models_dir / "sasrec" / "sasrec_full.pt", device
    )
    sasrec = SasrecRecommender(model, vocab, sources.popularity.ranking, device)
    full = context_at(settings, params, tables, settings.cutoff, None)
    lists = model_lists(sources, sasrec, full.users, k)
    rows: list[list[Any]] = []
    for days in HORIZONS:
        end = None if days is None else settings.cutoff + timedelta(days=days)
        context = build_context(interactions, items, settings.cutoff, end)
        users = sampled_users(context.users, lists["popularity"])
        row: list[Any] = [str(days or "full"), len(users)]
        for name in MODELS:
            metrics = evaluate_lists(
                users, lists[name], context.train_items, context.catalog_size, k
            )
            row.append(round(metrics[f"ndcg@{k}"], 4))
        LOGGER.info(
            "horizon=%s users=%d %s", row[0], row[1], dict(zip(MODELS, row[2:], strict=True))
        )
        rows.append(row)
    import wandb

    run = init_run(
        settings, job_type="analysis", name="horizon_analysis", config={"horizons": str(HORIZONS)}
    )
    columns = ["horizon_days", "users"]
    for name in MODELS:
        columns.append(f"{name}_ndcg@{k}")
    run.log({"horizon": wandb.Table(columns=columns, data=rows)})
    report = {"columns": columns, "rows": rows}
    (settings.results_dir / "horizon.json").write_text(json.dumps(report, indent=2) + "\n")
    run.finish()


if __name__ == "__main__":
    main()
