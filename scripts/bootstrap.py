"""Prepare a clean machine for every category of AMAZON_CATEGORIES.

Per category: data (W&B dataset artifact, else Hugging Face), models from W&B Artifacts,
product categories, Qdrant collection. Every step is skipped when its output already exists,
so the script is safe to re-run.
"""

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from shoprec.config import PROJECT_ROOT, Settings, load_settings
from shoprec.data.download import download_raw, raw_filenames
from shoprec.data.prepare import prepare
from shoprec.models.embeddings import load_embeddings
from shoprec.serving.vector_store import connect
from shoprec.utils import get_logger

LOGGER = get_logger("bootstrap")
ARTIFACTS = {"embeddings": "embeddings", "sasrec": "sasrec", "reranker": "reranker"}


def artifact_name(api: Any, settings: Settings, prefix: str) -> str:
    """Full name of the latest version of a category's artifact."""
    entity = os.environ.get("WANDB_ENTITY") or api.default_entity
    return f"{entity}/{settings.wandb_project}/{prefix}-{settings.category}:latest"


def ensure_data(settings: Settings, api: Any) -> None:
    """Fetch the prepared tables (W&B dataset artifact, else download and convert from HF)."""
    if (settings.processed_dir / "items.parquet").exists():
        LOGGER.info("Data already prepared in %s", settings.processed_dir)
        return
    try:
        name = artifact_name(api, settings, "dataset")
        LOGGER.info("Downloading %s", name)
        api.artifact(name).download(root=str(settings.processed_dir))
        return
    except Exception as error:
        LOGGER.warning(
            "No dataset artifact (%s): converting the raw files from Hugging Face", error
        )
    token = os.environ.get("HF_TOKEN") or None
    download_raw(settings.hf_dataset, settings.category, settings.raw_dir, token)
    raw_paths: dict[str, Path] = {}
    for kind, path in raw_filenames(settings.category).items():
        raw_paths[kind] = settings.raw_dir / path
    prepare(raw_paths, settings.processed_dir)


def ensure_artifacts(settings: Settings, api: Any) -> None:
    """Download the latest model artifacts from W&B into MODELS_DIR/<category>/."""
    for folder, prefix in ARTIFACTS.items():
        target = settings.category_models_dir / folder
        if target.exists() and any(target.iterdir()):
            LOGGER.info("Artifact already present: %s", target)
            continue
        name = artifact_name(api, settings, prefix)
        LOGGER.info("Downloading %s", name)
        api.artifact(name).download(root=str(target))


def run_script(name: str, *args: str) -> None:
    """Run another project script with the current interpreter."""
    subprocess.run([sys.executable, str(PROJECT_ROOT / "scripts" / name), *args], check=True)


def ensure_qdrant(settings: Settings) -> None:
    """Fill the category's Qdrant collection unless it already holds every product."""
    client = connect(settings.qdrant_url)
    expected = len(load_embeddings(settings.category_models_dir / "embeddings").item_ids)
    if client.collection_exists(settings.collection):
        count = client.count(settings.collection, exact=True).count
        if count == expected:
            LOGGER.info("Qdrant collection %s is complete (%d points)", settings.collection, count)
            return
    run_script("build_qdrant_index.py", "--category", settings.category, "--check", "0")


def bootstrap_category(settings: Settings, api: Any) -> None:
    """Run every preparation step of one category in order."""
    LOGGER.info("Bootstrapping %s", settings.category)
    ensure_data(settings, api)
    ensure_artifacts(settings, api)
    if not (settings.category_models_dir / "categories.parquet").exists():
        run_script("build_categories.py", "--category", settings.category)
    ensure_qdrant(settings)


def main() -> None:
    """Bootstrap every category of AMAZON_CATEGORIES."""
    import wandb

    settings = load_settings()
    api = wandb.Api()
    for category in settings.categories:
        bootstrap_category(settings.for_category(category), api)
    LOGGER.info("Bootstrap complete: %s", ", ".join(settings.categories))


if __name__ == "__main__":
    main()
