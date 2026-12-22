"""Refresh the README result tables of every category from results/<category>/*.json."""

import json
from pathlib import Path

from shoprec.config import PROJECT_ROOT, category_parser, load_settings
from shoprec.results import load_results, render_summary, update_readme, update_summary

README = PROJECT_ROOT / "README.md"


def _read(path: Path) -> dict:
    """JSON file, empty when missing."""
    return json.loads(path.read_text()) if path.exists() else {}


def main() -> None:
    """Rewrite the summary and detailed tables (all AMAZON_CATEGORIES, or --category only)."""
    args = category_parser(__doc__).parse_args()
    settings = load_settings()
    categories = [args.category] if args.category else list(settings.categories)
    for category in categories:
        current = settings.for_category(category)
        results = load_results(current.metrics_path)
        if not results:
            print(f"No results for {category} yet")
            continue
        update_readme(README, results, category)
        latency = _read(current.results_dir / "latency.json")
        drift = _read(current.results_dir / "drift.json")
        update_summary(README, render_summary(results, latency, drift), category)
        print(f"README tables of {category} updated")


if __name__ == "__main__":
    main()
