"""Step 2: co-occurrence recommender, tuned on the validation window, scored on the test period."""

from typing import Any

from shoprec.config import category_parser, load_params, load_settings
from shoprec.evaluation.protocol import Recommender
from shoprec.experiment import run_experiment
from shoprec.models.cooccurrence import CooccurrenceRecommender
from shoprec.models.popularity import PopularityRecommender
from shoprec.pipeline import Context, load_context, load_validation_context
from shoprec.tuning import grid_search
from shoprec.utils import set_seed

GRID = {
    "normalization": ["count", "cosine"],
    "window_days": [30, 365, 3650],
    "recency_decay": [0.5, 1.0],
    "min_count": [1, 2, 3],
}


def make_builder(context: Context, params: dict[str, Any]) -> Any:
    """Return a function that fits a co-occurrence model on `context` for a given config."""
    popularity = PopularityRecommender(params["popularity"]["recent_window_days"])
    popularity.fit(context.split.train, context.cutoff)

    def build(config: dict[str, Any]) -> Recommender:
        """Fit one configuration."""
        model = CooccurrenceRecommender(
            max_items=params["cooc"]["max_items"],
            window_days=config["window_days"],
            normalization=config["normalization"],
            recency_decay=config["recency_decay"],
            neighbors=params["cooc"]["neighbors"],
            fallback=popularity.ranking,
            min_count=config["min_count"],
        )
        return model.fit(context.split.train, context.cutoff)

    return build


def main() -> None:
    """Tune on validation, then evaluate the chosen configuration once on test."""
    args = category_parser(__doc__).parse_args()
    settings = load_settings(category=args.category)
    params = load_params(settings.params_path, settings.category)
    set_seed(settings.seed)
    k = params["eval"]["k"]
    validation = load_validation_context(settings, params)
    best = grid_search(settings, validation, make_builder(validation, params), GRID, "cooc", k)
    context = load_context(settings, params)
    model = make_builder(context, params)(best)
    label = (
        f"Co-occurrence ({best['normalization']}, {best['window_days']}d, "
        f"min_count={best['min_count']}) + popularity fill"
    )
    run_experiment(settings, context, model, "cooccurrence", 2, label, best, k)


if __name__ == "__main__":
    main()
