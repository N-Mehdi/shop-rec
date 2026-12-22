"""Step 3: "Similar products" from text/image embeddings, tuned on validation, scored on test."""

from pathlib import Path
from typing import Any

from shoprec.config import category_parser, load_params, load_settings
from shoprec.evaluation.protocol import evaluate_model
from shoprec.experiment import run_experiment
from shoprec.models.embeddings import ItemEmbeddings, load_embeddings
from shoprec.models.popularity import PopularityRecommender
from shoprec.models.similar import ExactIndex, SimilarItemsRecommender
from shoprec.pipeline import Context, load_context, load_validation_context
from shoprec.tracking import init_run
from shoprec.utils import get_logger, set_seed

LOGGER = get_logger("step3")
TEXT_WEIGHTS = [0.0, 0.25, 0.5, 0.75, 1.0]
BOOSTS = [0.0, 0.02, 0.05, 0.1]
NEW_CANDIDATES = [0, 10, 30]


class Builder:
    """Fit similar-item models on a context, caching one exact index per text weight."""

    def __init__(
        self, context: Context, embeddings: ItemEmbeddings, params: dict[str, Any]
    ) -> None:
        """Prepare the popularity fallback and the cold-item set of the context."""
        self.context = context
        self.embeddings = embeddings
        self.params = params["similar"]
        popularity = PopularityRecommender(params["popularity"]["recent_window_days"])
        self.fallback = popularity.fit(context.split.train, context.cutoff).ranking
        self.new_items = set(embeddings.item_ids) - context.train_items
        self.indexes: dict[float, ExactIndex] = {}
        self.caches: dict[tuple[float, int], dict[str, list[tuple[str, float]]]] = {}

    def index(self, text_weight: float) -> ExactIndex:
        """Exact index of fused vectors for one text weight."""
        if text_weight not in self.indexes:
            self.indexes = {
                text_weight: ExactIndex(
                    self.embeddings.item_ids, self.embeddings.fused(text_weight)
                )
            }
        return self.indexes[text_weight]

    def build(self, config: dict[str, Any]) -> SimilarItemsRecommender:
        """Create and precompute one configuration (neighbours shared across boosts)."""
        model = SimilarItemsRecommender(
            index=self.index(config["text_weight"]),
            history_items=self.params["history_items"],
            candidates_per_query=self.params["candidates_per_query"],
            recency_decay=self.params["recency_decay"],
            new_items=self.new_items,
            new_item_boost=config["new_item_boost"],
            new_candidates_per_query=config["new_candidates_per_query"],
            fallback=self.fallback,
        )
        key = (config["text_weight"], config["new_candidates_per_query"])
        if key not in self.caches:
            self.caches = {key: {}}
        model.cache = self.caches[key]
        return model.precompute(self.context.users)


def score(builder: Builder, config: dict[str, Any], k: int) -> dict[str, float]:
    """Validation metrics of one configuration."""
    context = builder.context
    metrics, _ = evaluate_model(
        builder.build(config), context.users, context.train_items, context.catalog_size, k
    )
    LOGGER.info(
        "val %s ndcg=%.4f new_ndcg=%.4f", config, metrics[f"ndcg@{k}"], metrics[f"new_ndcg@{k}"]
    )
    return metrics


def tune(settings: Any, builder: Builder, k: int) -> tuple[dict[str, Any], dict[str, Any]]:
    """Pick the text weight (no accent), then the new-item accent, by validation nDCG@k."""
    import wandb

    rows: list[list[Any]] = []
    best_plain: dict[str, Any] = {}
    best_score = -1.0
    for text_weight in TEXT_WEIGHTS:
        config = {"text_weight": text_weight, "new_item_boost": 0.0, "new_candidates_per_query": 0}
        metrics = score(builder, config, k)
        rows.append([str(config), metrics[f"ndcg@{k}"], metrics[f"new_ndcg@{k}"]])
        if metrics[f"ndcg@{k}"] > best_score:
            best_score, best_plain = metrics[f"ndcg@{k}"], config
    best_accent = dict(best_plain)
    for new_candidates in NEW_CANDIDATES:
        for boost in BOOSTS:
            config = {
                "text_weight": best_plain["text_weight"],
                "new_item_boost": boost,
                "new_candidates_per_query": new_candidates,
            }
            if boost == 0.0 and new_candidates == 0:
                continue
            metrics = score(builder, config, k)
            rows.append([str(config), metrics[f"ndcg@{k}"], metrics[f"new_ndcg@{k}"]])
            if metrics[f"ndcg@{k}"] > best_score:
                best_score, best_accent = metrics[f"ndcg@{k}"], config
    run = init_run(settings, job_type="tune", name="similar_tuning", config={})
    columns = ["config", f"ndcg@{k}", f"new_ndcg@{k}"]
    run.log({"validation": wandb.Table(columns=columns, data=rows)})
    run.summary.update({"best_plain": str(best_plain), "best_accent": str(best_accent)})
    run.finish()
    return best_plain, best_accent


def main() -> None:
    """Tune on validation, evaluate the text, image and fused variants on test."""
    parser = category_parser(__doc__)
    parser.add_argument("--embeddings", type=Path, default=None)
    args = parser.parse_args()
    settings = load_settings(category=args.category)
    params = load_params(settings.params_path, settings.category)
    set_seed(settings.seed)
    k = params["eval"]["k"]
    embeddings = load_embeddings(args.embeddings or settings.category_models_dir / "embeddings")
    validation = load_validation_context(settings, params)
    best_plain, best_accent = tune(settings, Builder(validation, embeddings, params), k)
    context = load_context(settings, params)
    builder = Builder(context, embeddings, params)
    no_accent = {"new_item_boost": 0.0, "new_candidates_per_query": 0}
    variants = [
        ("similar_text", "Similar products (text only)", {"text_weight": 1.0, **no_accent}),
        ("similar_image", "Similar products (CLIP image only)", {"text_weight": 0.0, **no_accent}),
        (
            "similar_fused",
            f"Similar products (text+image, w={best_plain['text_weight']})",
            best_plain,
        ),
        ("similar_fused_new", "Similar products (text+image) + new-item accent", best_accent),
    ]
    for key, label, config in variants:
        run_experiment(settings, context, builder.build(config), key, 3, label, config, k)


if __name__ == "__main__":
    main()
