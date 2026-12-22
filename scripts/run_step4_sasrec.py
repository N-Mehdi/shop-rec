"""Step 4: score the SASRec checkpoint trained on Kaggle (fetched from W&B / Kaggle output)."""

from pathlib import Path

from shoprec.config import category_parser, load_params, load_settings, resolve_device
from shoprec.experiment import run_experiment
from shoprec.models.popularity import PopularityRecommender
from shoprec.models.sasrec import SasrecRecommender, load_checkpoint
from shoprec.pipeline import load_context
from shoprec.utils import set_seed


class BatchedSasrec:
    """Adapter that computes every user's list in batches, then serves them one by one."""

    def __init__(self, recommender: SasrecRecommender, users: list, k: int) -> None:
        """Precompute all lists."""
        self.lists = recommender.recommend_batch(users, k)

    def recommend(self, user: object, k: int) -> list[str]:
        """Return the precomputed list of the user."""
        return self.lists[user.user_id][:k]


def variant_label(extra: dict) -> str:
    """Readable name of the variant selected on validation (window, initialisation)."""
    window = "all history"
    if extra.get("since_days"):
        window = f"{extra['since_days']}-day window"
    init = "content-initialised" if extra.get("content_init") else "random init"
    return f"SASRec ({window}, {init})"


def main() -> None:
    """Load sasrec_full.pt (trained before the cutoff) and evaluate it on the test period."""
    parser = category_parser(__doc__)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--key", default="sasrec")
    parser.add_argument("--label", default=None, help="default: built from the chosen variant")
    args = parser.parse_args()
    settings = load_settings(category=args.category)
    params = load_params(settings.params_path, settings.category)
    set_seed(settings.seed)
    k = params["eval"]["k"]
    device = resolve_device(settings.device)
    path = args.checkpoint or settings.category_models_dir / "sasrec" / "sasrec_full.pt"
    model, vocab, extra = load_checkpoint(path, device)
    context = load_context(settings, params)
    popularity = PopularityRecommender(params["popularity"]["recent_window_days"])
    fallback = popularity.fit(context.split.train, context.cutoff).ranking
    recommender = SasrecRecommender(model, vocab, fallback, device)
    adapter = BatchedSasrec(recommender, context.users, k)
    config = {**params["sasrec"], **extra, "checkpoint": path.name}
    label = args.label or variant_label(extra)
    run_experiment(settings, context, adapter, args.key, 4, label, config, k)


if __name__ == "__main__":
    main()
