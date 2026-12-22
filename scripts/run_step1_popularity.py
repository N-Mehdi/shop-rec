"""Step 1: popularity baselines (all-time and recent window) on the temporal split."""

from shoprec.config import category_parser, load_params, load_settings
from shoprec.experiment import run_experiment
from shoprec.models.popularity import PopularityRecommender
from shoprec.pipeline import load_context
from shoprec.utils import set_seed


def main() -> None:
    """Fit and evaluate both popularity variants."""
    args = category_parser(__doc__).parse_args()
    settings = load_settings(category=args.category)
    params = load_params(settings.params_path, settings.category)
    set_seed(settings.seed)
    context = load_context(settings, params)
    k = params["eval"]["k"]
    window = params["popularity"]["recent_window_days"]
    variants = [
        ("popularity_alltime", "Popularity (all-time)", None),
        ("popularity_recent", f"Popularity (last {window} days)", window),
    ]
    for key, label, window_days in variants:
        model = PopularityRecommender(window_days=window_days).fit(
            context.split.train, settings.cutoff
        )
        run_experiment(settings, context, model, key, 1, label, {"window_days": window_days}, k)


if __name__ == "__main__":
    main()
