"""Step 5: LightGBM reranker trained on the window before the cutoff, scored on the test period."""

import json
import time
from datetime import timedelta
from typing import Any

from shoprec.config import category_parser, load_params, load_settings
from shoprec.evaluation.bootstrap import paired_bootstrap, per_user_ndcg
from shoprec.evaluation.protocol import evaluate_lists, recommend_all
from shoprec.experiment import run_experiment
from shoprec.features.candidates import FEATURES
from shoprec.features.frames import candidates_at
from shoprec.models.embeddings import load_embeddings
from shoprec.models.reranker import (
    candidate_recall,
    importance,
    rank_candidates,
    save_booster,
    train_reranker,
)
from shoprec.pipeline import load_tables
from shoprec.results import load_results
from shoprec.tracking import init_run, log_artifact
from shoprec.utils import get_logger, set_seed

LOGGER = get_logger("step5")


class Precomputed:
    """Serve precomputed lists through the `recommend` interface."""

    def __init__(self, lists: dict[str, list[str]], fallback: list[str]) -> None:
        """Keep the reranked lists and a fallback ranking for users without candidates."""
        self.lists = lists
        self.fallback = fallback

    def recommend(self, user: object, k: int) -> list[str]:
        """Reranked list of the user."""
        return self.lists.get(user.user_id, self.fallback)[:k]


ABLATIONS = {
    "no SASRec features": ["sasrec_score", "sasrec_rank"],
    "no co-occurrence features": ["cooc_score", "cooc_rank"],
    "no content-similarity features": ["sim_fused", "sim_text", "sim_image", "sim_rank"],
    "no popularity/recency features": [
        "pop_recent",
        "pop_all",
        "pop_rank",
        "item_age_days",
        "item_last_sale_days",
    ],
}


def candidate_frames(settings: Any, params: dict[str, Any]) -> tuple[Any, ...]:
    """Labelled candidates of the window before the cutoff, and test candidates after it."""
    tables = load_tables(settings)
    embeddings = load_embeddings(settings.category_models_dir / "embeddings")
    val_cutoff = settings.cutoff - timedelta(days=params["split"]["rerank_window_days"])
    fit = candidates_at(
        settings, params, tables, embeddings, val_cutoff, settings.cutoff, "sasrec_val.pt"
    )
    test = candidates_at(
        settings, params, tables, embeddings, settings.cutoff, None, "sasrec_full.pt"
    )
    return fit, test


def ablation(
    fit_frame: Any, test_frame: Any, context: Any, section: dict, seed: int, k: int
) -> list[list[Any]]:
    """Retrain without each feature group and score on test."""
    rows: list[list[Any]] = []
    for name, dropped in ABLATIONS.items():
        kept: list[str] = []
        for feature in FEATURES:
            if feature not in dropped:
                kept.append(feature)
        booster = train_reranker(fit_frame, kept, section, seed, k)
        lists = rank_candidates(booster, test_frame, kept, k)
        metrics = evaluate_lists(
            context.users, fill(lists, context), context.train_items, context.catalog_size, k
        )
        LOGGER.info(
            "Ablation %s: recall@%d=%.4f ndcg@%d=%.4f",
            name,
            k,
            metrics[f"recall@{k}"],
            k,
            metrics[f"ndcg@{k}"],
        )
        rows.append([name, metrics[f"recall@{k}"], metrics[f"ndcg@{k}"]])
    return rows


def fill(lists: dict[str, list[str]], context: Any) -> dict[str, list[str]]:
    """Give an empty list to users without candidates."""
    complete: dict[str, list[str]] = {}
    for user in context.users:
        complete[user.user_id] = lists.get(user.user_id, [])
    return complete


SINGLE_MODELS = {
    "popularity_recent": "popularity",
    "cooccurrence": "cooccurrence",
    "similar_fused": "similar",
    "sasrec": "sasrec",
}


def best_single(results: dict[str, Any], k: int) -> str:
    """Results key of the single model with the best test nDCG@k (reported comparison only)."""
    best, best_score = "similar_fused", -1.0
    for key in SINGLE_MODELS:
        if key in results and results[key]["metrics"][f"ndcg@{k}"] > best_score:
            best, best_score = key, results[key]["metrics"][f"ndcg@{k}"]
    return best


def single_lists(sources: Any, name: str, users: list, k: int) -> dict[str, list[str]]:
    """Test lists of one single model fitted at the cutoff."""
    if name == "sasrec":
        return sources.sasrec.recommend_batch(users, k)
    model = getattr(sources, name)
    if name == "similar":
        model.precompute(users)
    return recommend_all(model, users, k)


def main() -> None:
    """Fit the reranker on the window before the cutoff, evaluate on test, run ablations."""
    args = category_parser(__doc__).parse_args()
    settings = load_settings(category=args.category)
    params = load_params(settings.params_path, settings.category)
    set_seed(settings.seed)
    k = params["eval"]["k"]
    section = params["reranker"]
    started = time.perf_counter()
    (fit_context, _, fit_frame), (test_context, test_sources, test_frame) = candidate_frames(
        settings, params
    )
    LOGGER.info("Training positives: %d", int(fit_frame["label"].sum()))
    booster = train_reranker(fit_frame, FEATURES, section, settings.seed, k)
    pool_recall = candidate_recall(test_frame, test_context.users)
    lists = rank_candidates(booster, test_frame, FEATURES, k)
    model = Precomputed(lists, test_sources.popularity.ranking)
    config = {
        **section,
        "best_iteration": booster.best_iteration,
        "features": FEATURES,
        "test_candidate_recall": pool_recall,
    }
    metrics = run_experiment(
        settings, test_context, model, "reranker", 5, "LightGBM reranker (all sources)", config, k
    )
    results = load_results(settings.metrics_path)
    baseline_key = best_single(results, k)
    baseline_lists = single_lists(test_sources, SINGLE_MODELS[baseline_key], test_context.users, k)
    reranked = recommend_all(model, test_context.users, k)
    delta, low, high = paired_bootstrap(
        per_user_ndcg(test_context.users, reranked, k),
        per_user_ndcg(test_context.users, baseline_lists, k),
        2000,
        settings.seed,
    )
    LOGGER.info("Reranker - %s: nDCG@%d %+.4f [%+.4f, %+.4f]", baseline_key, k, delta, low, high)
    ablations = ablation(fit_frame, test_frame, test_context, section, settings.seed, k)
    best_metrics = results[baseline_key]["metrics"]
    out_dir = settings.category_models_dir / "reranker"
    save_booster(booster, out_dir / "model.txt")
    (out_dir / "features.json").write_text(json.dumps(FEATURES, indent=2))
    run = init_run(settings, job_type="train", name="reranker-model", config=config)
    summary = {
        "test_candidate_recall": pool_recall,
        "fit_candidate_recall": candidate_recall(fit_frame, fit_context.users),
        "training_positives": int(fit_frame["label"].sum()),
        "seconds": time.perf_counter() - started,
        "best_single": baseline_key,
        "delta_ndcg_vs_best_single": delta,
        "delta_ci_low": low,
        "delta_ci_high": high,
    }
    for metric in (f"recall@{k}", f"ndcg@{k}"):
        summary[f"gain_vs_best_single_{metric}"] = metrics[metric] / best_metrics[metric] - 1
    run.summary.update(summary)
    import wandb

    gains = importance(booster)
    analysis = {"summary": summary, "ablation": ablations, "importance": gains}
    (settings.results_dir / "reranker.json").write_text(json.dumps(analysis, indent=2) + "\n")
    run.log(
        {
            "importance": wandb.Table(columns=["feature", "gain"], data=gains),
            "ablation": wandb.Table(
                columns=["variant", f"recall@{k}", f"ndcg@{k}"], data=ablations
            ),
        }
    )
    log_artifact(run, out_dir, f"reranker-{settings.category}", "model", config)
    run.finish()
    LOGGER.info("Summary: %s", summary)
    LOGGER.info("Top features: %s", gains[:8])


if __name__ == "__main__":
    main()
