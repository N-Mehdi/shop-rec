"""Product categories for monitoring: metadata category paths, else k-means on text embeddings."""

from typing import Any

import numpy as np
import polars as pl

from shoprec.config import category_parser, load_params, load_settings
from shoprec.features.categories import (
    cluster_names,
    coverage,
    metadata_paths,
    spherical_kmeans,
    top_categories,
)
from shoprec.models.embeddings import load_embeddings
from shoprec.utils import get_logger

LOGGER = get_logger("build_categories")


def kmeans_categories(
    text: np.ndarray, titles: list[str], params: dict[str, Any], seed: int
) -> Any:
    """Cluster ids and names from spherical k-means on the text embeddings."""
    _, labels = spherical_kmeans(text, params["n_clusters"], params["iterations"], seed)
    names = cluster_names(titles, labels, params["n_clusters"], params["name_words"])
    category_names: list[str] = []
    for label in labels:
        category_names.append(names[int(label)])
    return labels, category_names


def metadata_categories(paths: list[str], max_categories: int) -> tuple[np.ndarray, list[str]]:
    """Ids and names of the most frequent metadata paths (others grouped)."""
    names = top_categories(paths, max_categories)
    ids: dict[str, int] = {}
    labels: list[int] = []
    for name in names:
        if name not in ids:
            ids[name] = len(ids)
        labels.append(ids[name])
    return np.asarray(labels, dtype=np.int64), names


def main() -> None:
    """Write MODELS_DIR/<category>/categories.parquet (item_id, category_id, category, source)."""
    args = category_parser(__doc__).parse_args()
    settings = load_settings(category=args.category)
    params = load_params(settings.params_path, settings.category)["categories"]
    embeddings = load_embeddings(settings.category_models_dir / "embeddings")
    items = pl.read_parquet(settings.processed_dir / "items.parquet")
    table = pl.DataFrame({"item_id": embeddings.item_ids}).join(
        items.select("item_id", "title", "categories"), on="item_id", how="left"
    )
    paths = metadata_paths(
        table["categories"].to_list(), params["metadata_start"], params["metadata_depth"]
    )
    share = coverage(paths)
    if share >= params["min_coverage"]:
        source = "metadata"
        labels, names = metadata_categories(paths, params["max_categories"])
    else:
        source = "kmeans"
        titles = table["title"].fill_null("").to_list()
        labels, names = kmeans_categories(embeddings.text, titles, params, settings.seed)
    LOGGER.info(
        "%s: metadata path coverage %.1f%% -> %s categories", settings.category, share * 100, source
    )
    result = pl.DataFrame(
        {
            "item_id": embeddings.item_ids,
            "category_id": labels,
            "category": names,
            "source": [source] * len(names),
        }
    )
    path = settings.category_models_dir / "categories.parquet"
    result.write_parquet(path)
    sizes = result.group_by("category").len().sort("len", descending=True)
    for name, size in sizes.iter_rows():
        LOGGER.info("%6d  %s", size, name)


if __name__ == "__main__":
    main()
