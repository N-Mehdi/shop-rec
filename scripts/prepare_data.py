"""Convert the raw files of a category into Parquet tables and version them in W&B."""

import polars as pl

from shoprec.config import category_parser, load_params, load_settings
from shoprec.data.download import raw_filenames
from shoprec.data.prepare import prepare
from shoprec.data.split import build_eval_users, temporal_split
from shoprec.tracking import init_run, log_artifact
from shoprec.utils import get_logger

LOGGER = get_logger("prepare_data")


def main() -> None:
    """Write the Parquet tables, print the statistics used to check the cutoff, log the dataset."""
    parser = category_parser(__doc__)
    parser.add_argument("--no-artifact", action="store_true", help="skip the W&B dataset artifact")
    args = parser.parse_args()
    settings = load_settings(category=args.category)
    params = load_params(settings.params_path, settings.category)
    raw_paths = {}
    for kind, path in raw_filenames(settings.category).items():
        raw_paths[kind] = settings.raw_dir / path
    outputs = prepare(raw_paths, settings.processed_dir)
    interactions = pl.read_parquet(outputs["interactions"])
    items = pl.read_parquet(outputs["items"])
    split = temporal_split(interactions, settings.cutoff)
    users = build_eval_users(split)
    new_items = split.test.join(split.train, on="item_id", how="anti")["item_id"].n_unique()
    LOGGER.info(
        "%s: interactions=%d users=%d items(5-core)=%d items(meta)=%d",
        settings.category,
        interactions.height,
        interactions["user_id"].n_unique(),
        interactions["item_id"].n_unique(),
        items.height,
    )
    LOGGER.info(
        "cutoff %s: train=%d test=%d test users with history=%d new items=%d (eval cap %s)",
        settings.cutoff.date(),
        split.train.height,
        split.test.height,
        len(users),
        new_items,
        params["eval"]["max_users"] or "none",
    )
    stats = {
        "interactions": interactions.height,
        "users": interactions["user_id"].n_unique(),
        "items": items.height,
        "train_interactions": split.train.height,
        "test_interactions": split.test.height,
        "test_users_with_history": len(users),
        "new_items": new_items,
        "first_event": str(interactions["timestamp"].min()),
        "last_event": str(interactions["timestamp"].max()),
    }
    if args.no_artifact:
        return
    name = f"dataset-{settings.category}"
    run = init_run(settings, job_type="dataset", name=name, config=stats)
    run.summary.update(stats)
    log_artifact(run, settings.processed_dir, name, "dataset", stats)
    run.finish()


if __name__ == "__main__":
    main()
