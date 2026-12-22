"""Load a category's embeddings into its Qdrant collection (text/image/fused + payload)."""

import random
import time
from pathlib import Path
from typing import Any

import polars as pl

from shoprec.config import Settings, category_parser, load_params, load_settings
from shoprec.models.embeddings import load_embeddings
from shoprec.models.similar import ExactIndex
from shoprec.results import load_results
from shoprec.serving.vector_store import (
    connect,
    create_payload_index,
    similar_items,
    upsert_embeddings,
)
from shoprec.tracking import init_run
from shoprec.utils import get_logger

LOGGER = get_logger("build_qdrant_index")


def build_payloads(item_ids: list[str], items: pl.DataFrame, train_items: set[str]) -> list[dict]:
    """Product fields stored with each vector, aligned with the embedding rows."""
    table = pl.DataFrame({"item_id": item_ids}).join(items, on="item_id", how="left")
    payloads: list[dict] = []
    for row in table.select("item_id", "title", "price", "image_url", "store").iter_rows(
        named=True
    ):
        row["is_new"] = row["item_id"] not in train_items
        payloads.append(row)
    return payloads


def chosen_text_weight(settings: Settings, default: float) -> float:
    """Text weight selected on validation in step 3, or the params default."""
    entry = load_results(settings.metrics_path).get("similar_fused")
    if entry is None:
        return default
    return float(entry["config"]["text_weight"])


def hnsw_overlap(settings: Settings, client: Any, index: ExactIndex, sample: int, k: int) -> float:
    """Mean overlap@k between Qdrant HNSW neighbours and exact neighbours of random items."""
    random.seed(settings.seed)
    total = 0.0
    for item_id in random.sample(index.item_ids, sample):
        exact: set[str] = set()
        for name, _ in index.similar(item_id, k):
            exact.add(name)
        approx: set[str] = set()
        for name, _ in similar_items(client, settings.collection, item_id, k):
            approx.add(name)
        total += len(exact & approx) / k
    return total / sample


def main() -> None:
    """Upsert every product into the collection of the category (QDRANT_COLLECTION_<category>)."""
    parser = category_parser(__doc__)
    parser.add_argument("--embeddings", type=Path, default=None)
    parser.add_argument("--check", type=int, default=500, help="items compared with exact search")
    args = parser.parse_args()
    settings = load_settings(category=args.category)
    params = load_params(settings.params_path, settings.category)
    embeddings = load_embeddings(args.embeddings or settings.category_models_dir / "embeddings")
    text_weight = chosen_text_weight(settings, params["embeddings"]["text_weight"])
    fused = embeddings.fused(text_weight)
    items = pl.read_parquet(settings.processed_dir / "items.parquet")
    interactions = pl.read_parquet(settings.processed_dir / "interactions.parquet")
    train = interactions.filter(pl.col("timestamp") < settings.cutoff)
    train_items = set(train["item_id"].unique().to_list())
    payloads = build_payloads(embeddings.item_ids, items, train_items)
    client = connect(settings.qdrant_url)
    started = time.perf_counter()
    count = upsert_embeddings(client, settings.collection, embeddings, fused, payloads)
    create_payload_index(client, settings.collection)
    seconds = time.perf_counter() - started
    LOGGER.info(
        "Upserted %d points into %s in %.1fs (text_weight=%.2f)",
        count,
        settings.collection,
        seconds,
        text_weight,
    )
    if args.check:
        k = params["eval"]["k"]
        overlap = hnsw_overlap(
            settings, client, ExactIndex(embeddings.item_ids, fused), args.check, k
        )
        LOGGER.info("Qdrant HNSW vs exact overlap@%d on %d items: %.4f", k, args.check, overlap)
        run = init_run(
            settings,
            job_type="index",
            name="qdrant_index",
            config={"text_weight": text_weight, "points": count},
        )
        run.summary.update({f"hnsw_overlap@{k}": overlap, "upsert_seconds": seconds})
        run.finish()


if __name__ == "__main__":
    main()
