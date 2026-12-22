"""Paired bootstrap of nDCG@10 differences between single models, on validation and test."""

import json
from datetime import timedelta
from typing import Any

from shoprec.config import category_parser, load_params, load_settings, resolve_device
from shoprec.evaluation.bootstrap import paired_bootstrap, per_user_ndcg
from shoprec.evaluation.protocol import recommend_all
from shoprec.models.embeddings import load_embeddings
from shoprec.models.sasrec import SasrecRecommender, load_checkpoint
from shoprec.pipeline import context_at, load_tables
from shoprec.system import build_sources
from shoprec.tracking import init_run
from shoprec.utils import get_logger

LOGGER = get_logger("compare_models")
PAIRS = [
    ("sasrec", "popularity"),
    ("cooccurrence", "popularity"),
    ("similar", "popularity"),
    ("similar", "sasrec"),
]


def lists_at(settings: Any, params: dict, cutoff: Any, end: Any, checkpoint: str) -> tuple:
    """Users and the lists of each single model fitted at `cutoff`."""
    k = params["eval"]["k"]
    device = resolve_device(settings.device)
    tables = load_tables(settings)
    interactions, items = tables
    embeddings = load_embeddings(settings.category_models_dir / "embeddings")
    sources = build_sources(
        interactions, items, embeddings, cutoff, params, None, device, settings.metrics_path
    )
    model, vocab, _ = load_checkpoint(settings.category_models_dir / "sasrec" / checkpoint, device)
    users = context_at(settings, params, tables, cutoff, end).users
    sources.similar.precompute(users)
    lists = {
        "popularity": recommend_all(sources.popularity, users, k),
        "cooccurrence": recommend_all(sources.cooccurrence, users, k),
        "similar": recommend_all(sources.similar, users, k),
        "sasrec": SasrecRecommender(
            model, vocab, sources.popularity.ranking, device
        ).recommend_batch(users, k),
    }
    return users, lists


def main() -> None:
    """Log mean difference and 95% interval of every pair on both periods."""
    args = category_parser(__doc__).parse_args()
    settings = load_settings(category=args.category)
    params = load_params(settings.params_path, settings.category)
    k = params["eval"]["k"]
    val_cutoff = settings.cutoff - timedelta(days=params["split"]["rerank_window_days"])
    periods = {
        "validation": lists_at(settings, params, val_cutoff, settings.cutoff, "sasrec_val.pt"),
        "test": lists_at(settings, params, settings.cutoff, None, "sasrec_full.pt"),
    }
    rows: list[list[Any]] = []
    for period, (users, lists) in periods.items():
        scores: dict[str, Any] = {}
        for name, model_lists in lists.items():
            scores[name] = per_user_ndcg(users, model_lists, k)
        for first, second in PAIRS:
            mean, low, high = paired_bootstrap(scores[first], scores[second], 2000, settings.seed)
            LOGGER.info("%s %s - %s: %+.4f [%+.4f, %+.4f]", period, first, second, mean, low, high)
            rows.append([period, f"{first} - {second}", mean, low, high])
    import wandb

    run = init_run(settings, job_type="analysis", name="paired_bootstrap", config={"samples": 2000})
    columns = ["period", "pair", f"delta_ndcg@{k}", "ci_low", "ci_high"]
    run.log({"bootstrap": wandb.Table(columns=columns, data=rows)})
    report = {"columns": columns, "rows": rows}
    (settings.results_dir / "bootstrap.json").write_text(json.dumps(report, indent=2) + "\n")
    run.finish()


if __name__ == "__main__":
    main()
