"""Qdrant collection of product vectors (named vectors: text, image, fused)."""

from typing import Any

import numpy as np

from shoprec.models.embeddings import ItemEmbeddings
from shoprec.utils import get_logger

LOGGER = get_logger(__name__)


def connect(url: str) -> Any:
    """Return a Qdrant client (`:memory:` gives an in-process instance for tests)."""
    from qdrant_client import QdrantClient

    if url == ":memory:":
        return QdrantClient(location=":memory:")
    return QdrantClient(url=url, timeout=60)


def ensure_collection(client: Any, name: str, dims: dict[str, int]) -> None:
    """Create the collection if it does not exist (never drops an existing one)."""
    from qdrant_client import models

    if client.collection_exists(name):
        LOGGER.info("Collection %s exists: points will be upserted", name)
        return
    config: dict[str, Any] = {}
    for vector_name, size in dims.items():
        config[vector_name] = models.VectorParams(size=size, distance=models.Distance.COSINE)
    client.create_collection(name, vectors_config=config)


def upsert_embeddings(
    client: Any,
    name: str,
    embeddings: ItemEmbeddings,
    fused: np.ndarray,
    payloads: list[dict[str, Any]],
    batch_size: int = 512,
) -> int:
    """Insert or replace one point per item; the point id is the item's row number."""
    from qdrant_client import models

    dims = {
        "text": embeddings.text.shape[1],
        "image": embeddings.image.shape[1],
        "fused": fused.shape[1],
    }
    ensure_collection(client, name, dims)
    total = len(embeddings.item_ids)
    for start in range(0, total, batch_size):
        points = []
        for row in range(start, min(start + batch_size, total)):
            vectors = {
                "text": embeddings.text[row].tolist(),
                "image": embeddings.image[row].tolist(),
                "fused": fused[row].tolist(),
            }
            points.append(models.PointStruct(id=row, vector=vectors, payload=payloads[row]))
        client.upsert(name, points=points, wait=True)
    return total


def find_point_id(client: Any, name: str, item_id: str) -> int | None:
    """Look up the point id of an item through its payload."""
    from qdrant_client import models

    condition = models.FieldCondition(key="item_id", match=models.MatchValue(value=item_id))
    points, _ = client.scroll(name, scroll_filter=models.Filter(must=[condition]), limit=1)
    if not points:
        return None
    return int(points[0].id)


def similar_items(
    client: Any,
    name: str,
    item_id: str,
    k: int,
    vector: str = "fused",
    only_new: bool = False,
    point_id: int | None = None,
) -> list[tuple[str, float]]:
    """Return the k nearest products of `item_id` (optionally restricted to new products).

    Pass `point_id` (the embedding row) to skip the payload lookup.
    """
    from qdrant_client import models

    if point_id is None:
        point_id = find_point_id(client, name, item_id)
    if point_id is None:
        return []
    query_filter = None
    if only_new:
        condition = models.FieldCondition(key="is_new", match=models.MatchValue(value=True))
        query_filter = models.Filter(must=[condition])
    response = client.query_points(
        name,
        query=point_id,
        using=vector,
        limit=k,
        query_filter=query_filter,
        with_payload=["item_id"],
    )
    neighbours: list[tuple[str, float]] = []
    for point in response.points:
        if point.payload["item_id"] != item_id:
            neighbours.append((point.payload["item_id"], float(point.score)))
    return neighbours[:k]


def create_payload_index(client: Any, name: str) -> None:
    """Index the payload fields used for lookups and filters."""
    from qdrant_client import models

    client.create_payload_index(name, "item_id", models.PayloadSchemaType.KEYWORD)
    client.create_payload_index(name, "is_new", models.PayloadSchemaType.BOOL)
