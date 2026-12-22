"""Settings loaded from environment variables (.env) and configs/params.toml."""

import argparse
import copy
import os
import tomllib
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_ROOT = PROJECT_ROOT / "results"


def _env(name: str, default: str | None = None) -> str:
    """Read an environment variable, raising if it is missing and has no default."""
    value = os.environ.get(name, default)
    if value is None:
        raise KeyError(f"Missing environment variable {name}; see .env.example")
    return value


def parse_categories(value: str, default: str) -> list[str]:
    """Comma-separated category names (AMAZON_CATEGORIES), the default category when empty."""
    categories: list[str] = []
    for part in value.split(","):
        name = part.strip()
        if name and name not in categories:
            categories.append(name)
    if not categories:
        categories.append(default)
    return categories


def category_label(category: str) -> str:
    """Human-readable name of a category (Video_Games -> Video Games)."""
    return category.replace("_", " ")


def category_slug(category: str) -> str:
    """Lower-case, hyphenated name used in Kaggle kernel ids (Video_Games -> video-games)."""
    return category.lower().replace("_", "-")


def kernel_slug(job: str, category: str) -> str:
    """Kaggle kernel slug of a GPU job for a category (shop-rec-<job>-<category>)."""
    return f"shop-rec-{job}-{category_slug(category)}"


def kaggle_owner(explicit: str | None) -> str | None:
    """Kernel owner: --owner, else KAGGLE_USERNAME from the environment (after load_settings)."""
    return explicit or os.environ.get("KAGGLE_USERNAME")


@dataclass(frozen=True)
class Settings:
    """Runtime settings read from the environment, for one category."""

    hf_dataset: str
    category: str
    categories: tuple[str, ...]
    data_dir: Path
    models_dir: Path
    cutoff: datetime
    seed: int
    device: str
    wandb_project: str
    qdrant_url: str
    qdrant_collection: str
    api_host: str
    api_port: int
    api_url: str
    top_k: int
    params_path: Path
    results_root: Path = RESULTS_ROOT

    @property
    def raw_dir(self) -> Path:
        """Folder holding raw downloads."""
        return self.data_dir / "raw" / self.category

    @property
    def processed_dir(self) -> Path:
        """Folder holding cleaned Parquet tables."""
        return self.data_dir / "processed" / self.category

    @property
    def category_models_dir(self) -> Path:
        """Folder holding trained artefacts for the current category."""
        return self.models_dir / self.category

    @property
    def results_dir(self) -> Path:
        """Folder of the metrics, latency and drift reports of the current category."""
        return self.results_root / self.category

    @property
    def metrics_path(self) -> Path:
        """Metrics and selected configurations of every experiment of the category."""
        return self.results_dir / "metrics.json"

    @property
    def collection(self) -> str:
        """Qdrant collection of the category: QDRANT_COLLECTION + category, lower case."""
        return f"{self.qdrant_collection}_{self.category}".lower()

    def for_category(self, category: str) -> "Settings":
        """Same settings for another category."""
        return replace(self, category=category)


def resolve_device(requested: str) -> str:
    """Return the requested torch device, falling back to CPU when CUDA is absent."""
    if requested != "cuda":
        return requested
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _resolve_path(value: str) -> Path:
    """Resolve a path relative to the project root."""
    path = Path(value)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def load_settings(env_file: Path | None = None, category: str | None = None) -> Settings:
    """Load settings from the environment (.env first); `category` overrides AMAZON_CATEGORY."""
    dotenv_path = env_file or PROJECT_ROOT / ".env"
    if dotenv_path.exists():
        load_dotenv(dotenv_path, override=False)
    default_category = _env("AMAZON_CATEGORY")
    categories = parse_categories(_env("AMAZON_CATEGORIES", ""), default_category)
    return Settings(
        hf_dataset=_env("HF_DATASET", "McAuley-Lab/Amazon-Reviews-2023"),
        category=category or default_category,
        categories=tuple(categories),
        data_dir=_resolve_path(_env("DATA_DIR", "./data")),
        models_dir=_resolve_path(_env("MODELS_DIR", "./models")),
        cutoff=datetime.fromisoformat(_env("SPLIT_CUTOFF_DATE")),
        seed=int(_env("SEED", "42")),
        device=_env("DEVICE", "cpu"),
        wandb_project=_env("WANDB_PROJECT", "shop-rec"),
        qdrant_url=_env("QDRANT_URL", "http://localhost:6333"),
        qdrant_collection=_env("QDRANT_COLLECTION", "products"),
        api_host=_env("API_HOST", "0.0.0.0"),
        api_port=int(_env("API_PORT", "8000")),
        api_url=_env("API_URL", "http://localhost:8000"),
        top_k=int(_env("TOP_K", "10")),
        params_path=_resolve_path(_env("PARAMS_PATH", "configs/params.toml")),
    )


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively overlay `override` on a copy of `base`."""
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_params(path: Path, category: str | None = None) -> dict[str, Any]:
    """Load hyperparameters from a TOML file, applying the [overrides.<category>] tables."""
    with path.open("rb") as handle:
        params = tomllib.load(handle)
    overrides = params.pop("overrides", {})
    if category is not None and category in overrides:
        params = _merge(params, overrides[category])
    return params


def category_parser(description: str | None) -> argparse.ArgumentParser:
    """Argument parser with the --category option shared by every script."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--category", default=None, help="Amazon category (default: AMAZON_CATEGORY)"
    )
    return parser
