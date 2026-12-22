"""Text (sentence-transformers) and image (CLIP ViT-B/32) embeddings of the catalog."""

import io
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from shoprec.utils import get_logger

LOGGER = get_logger(__name__)


@dataclass
class ItemEmbeddings:
    """Embedding matrices aligned with `item_ids` (rows are L2-normalised)."""

    item_ids: list[str]
    text: np.ndarray
    image: np.ndarray
    has_image: np.ndarray

    def fused(self, text_weight: float) -> np.ndarray:
        """Concatenate weighted text and image vectors; cosine = weighted sum of cosines."""
        text_part = self.text.astype(np.float32) * np.sqrt(text_weight)
        image_part = self.image.astype(np.float32) * np.sqrt(1.0 - text_weight)
        return normalize(np.hstack([text_part, image_part]))


def normalize(matrix: np.ndarray) -> np.ndarray:
    """L2-normalise rows, leaving zero rows untouched."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype(np.float32)


def item_texts(items: pl.DataFrame, max_chars: int) -> list[str]:
    """Build the text of each item: title, then description (truncated)."""
    texts: list[str] = []
    for title, description in items.select("title", "description").iter_rows():
        text = f"{title or ''}. {description or ''}".strip(" .")
        texts.append(text[:max_chars])
    return texts


def encode_texts(texts: list[str], model_name: str, batch_size: int, device: str) -> np.ndarray:
    """Encode texts with a sentence-transformers model."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name, device=device)
    vectors = model.encode(texts, batch_size=batch_size, show_progress_bar=True,
                           normalize_embeddings=True, convert_to_numpy=True)
    return vectors.astype(np.float32)


def fetch_image(session: Any, url: str | None, timeout: float) -> Any:
    """Download one image, returning None on any failure."""
    from PIL import Image

    if not url:
        return None
    try:
        response = session.get(url, timeout=timeout)
        response.raise_for_status()
        return Image.open(io.BytesIO(response.content)).convert("RGB")
    except Exception:  # noqa: BLE001 - a broken image must not stop the batch
        return None


class ClipEncoder:
    """CLIP image and text towers sharing one embedding space."""

    def __init__(self, model_name: str, pretrained: str, device: str) -> None:
        """Load the CLIP model and its preprocessing."""
        import open_clip
        import torch

        self.torch = torch
        self.device = device
        model, _, preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
        self.model = model.to(device).eval()
        self.preprocess = preprocess
        self.tokenizer = open_clip.get_tokenizer(model_name)

    def encode_images(self, images: list[Any]) -> np.ndarray:
        """Encode a list of PIL images."""
        tensors = []
        for image in images:
            tensors.append(self.preprocess(image))
        batch = self.torch.stack(tensors).to(self.device)
        with self.torch.no_grad():
            features = self.model.encode_image(batch).float()
        return normalize(features.cpu().numpy())

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        """Encode short texts (titles) with the CLIP text tower."""
        tokens = self.tokenizer(texts).to(self.device)
        with self.torch.no_grad():
            features = self.model.encode_text(tokens).float()
        return normalize(features.cpu().numpy())


def encode_catalog_images(
    urls: list[str | None],
    titles: list[str],
    encoder: ClipEncoder,
    batch_size: int,
    workers: int,
    timeout: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode product images; items whose image fails get the CLIP text vector of their title."""
    import requests
    from requests.adapters import HTTPAdapter

    session = requests.Session()
    session.mount("https://", HTTPAdapter(pool_connections=workers, pool_maxsize=workers))
    vectors: list[np.ndarray] = []
    has_image = np.zeros(len(urls), dtype=bool)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(urls), batch_size):
            chunk = urls[start : start + batch_size]
            images = list(pool.map(lambda url: fetch_image(session, url, timeout), chunk))
            chunk_vectors = encode_titles_for_missing(images, titles[start : start + batch_size], encoder)
            for offset, image in enumerate(images):
                has_image[start + offset] = image is not None
            vectors.append(chunk_vectors)
            if (start // batch_size) % 50 == 0:
                LOGGER.info("images %d/%d", start + len(chunk), len(urls))
    return np.vstack(vectors), has_image


def encode_titles_for_missing(images: list[Any], titles: list[str], encoder: ClipEncoder) -> np.ndarray:
    """Encode available images, and the CLIP text of the title for missing ones."""
    dim = encoder.model.visual.output_dim
    result = np.zeros((len(images), dim), dtype=np.float32)
    present: list[int] = []
    missing: list[int] = []
    for index, image in enumerate(images):
        if image is None:
            missing.append(index)
        else:
            present.append(index)
    if present:
        present_images = []
        for index in present:
            present_images.append(images[index])
        result[present] = encoder.encode_images(present_images)
    if missing:
        missing_titles = []
        for index in missing:
            missing_titles.append(titles[index] or "product")
        result[missing] = encoder.encode_texts(missing_titles)
    return result


def save_embeddings(embeddings: ItemEmbeddings, out_dir: Path) -> None:
    """Write embeddings as float16 .npy files plus the aligned item table."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"item_id": embeddings.item_ids, "has_image": embeddings.has_image}).write_parquet(
        out_dir / "items.parquet"
    )
    np.save(out_dir / "text.npy", embeddings.text.astype(np.float16))
    np.save(out_dir / "image.npy", embeddings.image.astype(np.float16))


def load_embeddings(out_dir: Path) -> ItemEmbeddings:
    """Read embeddings written by `save_embeddings`."""
    table = pl.read_parquet(out_dir / "items.parquet")
    return ItemEmbeddings(
        item_ids=table["item_id"].to_list(),
        text=np.load(out_dir / "text.npy").astype(np.float32),
        image=np.load(out_dir / "image.npy").astype(np.float32),
        has_image=table["has_image"].to_numpy(),
    )


def compute_embeddings(items: pl.DataFrame, params: dict[str, Any], device: str) -> ItemEmbeddings:
    """Compute text and image embeddings for every item of the table."""
    config = params["embeddings"]
    LOGGER.info("Encoding %d texts with %s on %s", items.height, config["text_model"], device)
    text = encode_texts(item_texts(items, config["max_text_chars"]), config["text_model"],
                        config["text_batch_size"], device)
    encoder = ClipEncoder(config["image_model"], config["image_pretrained"], device)
    LOGGER.info("Encoding %d images with CLIP %s", items.height, config["image_model"])
    image, has_image = encode_catalog_images(
        items["image_url"].to_list(), items["title"].to_list(), encoder,
        config["image_batch_size"], config["download_workers"], config["download_timeout"],
    )
    return ItemEmbeddings(items["item_id"].to_list(), text, image, has_image)
