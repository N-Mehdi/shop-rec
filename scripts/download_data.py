"""Announce the size of the 5-core ratings and metadata of a category, then download them."""

import os

from shoprec.config import category_parser, load_settings
from shoprec.data.download import download_raw, remote_sizes
from shoprec.utils import get_logger

LOGGER = get_logger("download_data")


def main() -> None:
    """Print the download size and fetch the files unless --dry-run is given."""
    parser = category_parser(__doc__)
    parser.add_argument("--dry-run", action="store_true", help="only print the sizes")
    args = parser.parse_args()
    settings = load_settings(category=args.category)
    token = os.environ.get("HF_TOKEN") or None
    sizes = remote_sizes(settings.hf_dataset, settings.category, token)
    total = 0
    for kind, size in sizes.items():
        LOGGER.info("%s: %.1f MB", kind, size / 1e6)
        total += size
    LOGGER.info("Total download for %s: %.1f MB", settings.category, total / 1e6)
    if args.dry_run:
        return
    download_raw(settings.hf_dataset, settings.category, settings.raw_dir, token)


if __name__ == "__main__":
    main()
