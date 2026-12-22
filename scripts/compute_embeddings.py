"""Compute text + CLIP image embeddings of the catalog (use --sample to test on CPU)."""

from pathlib import Path

from shoprec.config import category_parser, load_params, load_settings
from shoprec.jobs import run_embeddings


def main() -> None:
    """Run the embeddings job and write its outputs."""
    parser = category_parser(__doc__)
    parser.add_argument("--sample", action="store_true", help="encode a small random sample")
    parser.add_argument("--out", type=Path, default=None, help="output folder")
    args = parser.parse_args()
    settings = load_settings(category=args.category)
    params = load_params(settings.params_path, settings.category)
    suffix = "embeddings_sample" if args.sample else "embeddings"
    out_dir = args.out or settings.category_models_dir / suffix
    run_embeddings(settings, params, args.sample, out_dir)


if __name__ == "__main__":
    main()
