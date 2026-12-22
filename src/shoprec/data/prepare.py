"""Convert the raw files into clean Parquet tables: interactions (5-core ratings) and items."""

import json
from pathlib import Path
from typing import Any

import polars as pl

RATING_SCHEMA = {
    "user_id": pl.String,
    "parent_asin": pl.String,
    "rating": pl.Float64,
    "timestamp": pl.Int64,
}


def load_interactions(ratings_path: Path) -> pl.DataFrame:
    """Read 5-core ratings as interactions, keeping the first event of each (user, item) pair."""
    raw = pl.scan_csv(ratings_path, schema=RATING_SCHEMA)
    frame = raw.select(
        pl.col("user_id"),
        pl.col("parent_asin").alias("item_id"),
        pl.from_epoch("timestamp", time_unit="ms").alias("timestamp"),
        pl.col("rating"),
    )
    frame = frame.drop_nulls(["user_id", "item_id", "timestamp"])
    frame = frame.sort("timestamp").unique(["user_id", "item_id"], keep="first", maintain_order=True)
    return frame.sort(["user_id", "timestamp"]).collect()


def _parse_price(value: Any) -> float | None:
    """Return the price as a float, or None when it is missing or not numeric."""
    if value is None:
        return None
    try:
        return float(str(value).replace("$", "").replace(",", ""))
    except ValueError:
        return None


def _first_image(images: list[dict[str, Any]] | None) -> tuple[str | None, str | None]:
    """Return the (large, thumb) URLs of the main image, falling back to the first one."""
    if not images:
        return None, None
    chosen = images[0]
    for image in images:
        if image.get("variant") == "MAIN":
            chosen = image
            break
    large = chosen.get("large") or chosen.get("hi_res")
    return large, chosen.get("thumb")


def _join_text(parts: list[str] | None) -> str:
    """Join a list of text fragments into one string."""
    if not parts:
        return ""
    return " ".join(parts).strip()


def parse_meta_record(record: dict[str, Any]) -> dict[str, Any]:
    """Keep the metadata fields used downstream (no rating aggregates: they leak the future)."""
    large, thumb = _first_image(record.get("images"))
    return {
        "item_id": record["parent_asin"],
        "title": record.get("title") or "",
        "description": _join_text(record.get("description")),
        "features": _join_text(record.get("features")),
        "store": record.get("store") or "",
        "main_category": record.get("main_category") or "",
        "categories": record.get("categories") or [],
        "price": _parse_price(record.get("price")),
        "image_url": large,
        "thumb_url": thumb,
    }


def load_items(meta_path: Path, keep: set[str] | None = None) -> pl.DataFrame:
    """Read the metadata JSONL into an items table, one row per parent_asin (only `keep` ids)."""
    rows: list[dict[str, Any]] = []
    with meta_path.open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            if keep is None or record.get("parent_asin") in keep:
                rows.append(parse_meta_record(record))
    schema = {
        "item_id": pl.String,
        "title": pl.String,
        "description": pl.String,
        "features": pl.String,
        "store": pl.String,
        "main_category": pl.String,
        "categories": pl.List(pl.String),
        "price": pl.Float64,
        "image_url": pl.String,
        "thumb_url": pl.String,
    }
    items = pl.DataFrame(rows, schema=schema)
    return items.unique("item_id", keep="first", maintain_order=True)


def prepare(raw_paths: dict[str, Path], processed_dir: Path) -> dict[str, Path]:
    """Write interactions.parquet and items.parquet (catalog = 5-core items) and return paths."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    interactions = load_interactions(raw_paths["ratings"])
    items = load_items(raw_paths["meta"], set(interactions["item_id"].unique().to_list()))
    outputs = {
        "interactions": processed_dir / "interactions.parquet",
        "items": processed_dir / "items.parquet",
    }
    interactions.write_parquet(outputs["interactions"])
    items.write_parquet(outputs["items"])
    return outputs
