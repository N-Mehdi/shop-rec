"""Download Amazon Reviews 2023 files (5-core ratings and metadata) from the Hugging Face Hub."""

from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

from shoprec.utils import get_logger

LOGGER = get_logger(__name__)


def raw_filenames(category: str) -> dict[str, str]:
    """Return the repository paths of the 5-core ratings and the metadata of a category."""
    return {
        "ratings": f"benchmark/5core/rating_only/{category}.csv",
        "meta": f"raw/meta_categories/meta_{category}.jsonl",
    }


def remote_sizes(repo_id: str, category: str, token: str | None = None) -> dict[str, int]:
    """Return the size in bytes of each raw file on the Hub."""
    api = HfApi(token=token)
    names = raw_filenames(category)
    paths = list(names.values())
    infos = api.get_paths_info(repo_id, paths, repo_type="dataset")
    sizes: dict[str, int] = {}
    for kind, path in names.items():
        for info in infos:
            if info.path == path:
                sizes[kind] = int(info.size)
    return sizes


def download_raw(
    repo_id: str,
    category: str,
    raw_dir: Path,
    token: str | None = None,
    kinds: tuple[str, ...] = ("ratings", "meta"),
) -> dict[str, Path]:
    """Download the 5-core ratings and/or the metadata, skipping files already present."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    local: dict[str, Path] = {}
    for kind, path in raw_filenames(category).items():
        if kind not in kinds:
            continue
        target = raw_dir / path
        if target.exists():
            LOGGER.info("Already downloaded: %s", target)
        else:
            LOGGER.info("Downloading %s", path)
            hf_hub_download(repo_id, path, repo_type="dataset", local_dir=raw_dir, token=token)
        local[kind] = target
    return local
