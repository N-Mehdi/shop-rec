"""Download the outputs of a finished Kaggle kernel and version them as a W&B artifact."""

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from shoprec.config import category_parser, kaggle_owner, kernel_slug, load_settings
from shoprec.tracking import init_run, log_artifact
from shoprec.utils import get_logger

LOGGER = get_logger("fetch_kaggle_output")
ARTIFACT_TYPES = {"embeddings": "embeddings", "sasrec": "model"}
SUMMARY_KEYS = (
    "seconds",
    "items",
    "with_image",
    "best_val_ndcg@10",
    "best_epoch",
    "epochs_trained",
)


def download(kernel: str, target: Path) -> Path:
    """Run `kaggle kernels output` into a fresh temporary folder and return the job folder."""
    tmp = Path(tempfile.mkdtemp(prefix="kaggle-output-"))
    subprocess.run(["kaggle", "kernels", "output", kernel, "-p", str(tmp)], check=True)
    candidates = sorted(tmp.rglob("manifest.json"))
    if not candidates:
        raise FileNotFoundError(f"no manifest.json in the output of {kernel}")
    source = candidates[0].parent
    target.mkdir(parents=True, exist_ok=True)
    for path in source.iterdir():
        if path.is_file():
            shutil.copy2(path, target / path.name)
    return target


def main() -> None:
    """Fetch the job outputs into MODELS_DIR/<category>/<job> and log them to W&B."""
    parser = category_parser(__doc__)
    parser.add_argument("job", choices=sorted(ARTIFACT_TYPES))
    parser.add_argument("--owner", default=None, help="Kaggle username (default KAGGLE_USERNAME)")
    args = parser.parse_args()
    settings = load_settings(category=args.category)
    owner = kaggle_owner(args.owner)
    if not owner:
        parser.error("set KAGGLE_USERNAME or pass --owner")
    kernel = f"{owner}/{kernel_slug(args.job, settings.category)}"
    target = settings.category_models_dir / args.job
    download(kernel, target)
    manifest = json.loads((target / "manifest.json").read_text())
    if manifest.get("category") != settings.category:
        raise ValueError(f"{kernel} produced {manifest.get('category')}, not {settings.category}")
    manifest["kaggle_kernel"] = kernel
    LOGGER.info("Fetched %s into %s", kernel, target)
    config = dict(manifest)
    config.pop("curve", None)
    config.pop("full_curve", None)
    name = f"{args.job}-{settings.category}"
    run = init_run(settings, job_type=f"{args.job}-train", name=name, config=config)
    for point in manifest.get("curve", []):
        run.log(point)
    for key in SUMMARY_KEYS:
        if key in manifest:
            run.summary[key] = manifest[key]
    log_artifact(run, target, name, ARTIFACT_TYPES[args.job], manifest)
    run.finish()


if __name__ == "__main__":
    main()
