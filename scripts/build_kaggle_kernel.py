"""Build a self-contained Kaggle kernel (code + wheel + params) for a GPU job and a category."""

import base64
import json
import os
import subprocess
from pathlib import Path

from shoprec.config import (
    PROJECT_ROOT,
    Settings,
    category_parser,
    kaggle_owner,
    kernel_slug,
    load_settings,
)

TEMPLATE = PROJECT_ROOT / "kaggle" / "kernel_template.py"
REQUIREMENTS = {
    "embeddings": "open_clip_torch sentence-transformers polars python-dotenv huggingface_hub",
    "sasrec": "polars python-dotenv huggingface_hub wandb",
}
KERNEL_SOURCES = {"sasrec": ["embeddings"]}
PUBLIC_ENV = ["HF_DATASET", "SPLIT_CUTOFF_DATE", "SEED", "WANDB_PROJECT"]


def build_dir(job: str, category: str) -> Path:
    """Folder of the generated kernel (git-ignored)."""
    return PROJECT_ROOT / "kaggle" / job / "build" / category


def build_wheel(out_dir: Path) -> Path:
    """Build the shoprec wheel with uv and return its path."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("shoprec-*.whl"):
        old.unlink()
    subprocess.run(
        ["uv", "build", "--wheel", "--out-dir", str(out_dir)], check=True, cwd=PROJECT_ROOT
    )
    wheels = sorted(out_dir.glob("shoprec-*.whl"))
    return wheels[-1]


def public_env(category: str) -> dict[str, str]:
    """Non-secret settings baked into the kernel; AMAZON_CATEGORY is the kernel's category."""
    env: dict[str, str] = {"AMAZON_CATEGORY": category, "AMAZON_CATEGORIES": category}
    for name in PUBLIC_ENV:
        if os.environ.get(name):
            env[name] = os.environ[name]
    return env


def render(job: str, wheel: Path, params_path: Path, category: str) -> str:
    """Fill the kernel template placeholders."""
    source = TEMPLATE.read_text(encoding="utf-8")
    replacements = {
        '"__JOB__"': json.dumps(job),
        '"__WHEEL_NAME__"': json.dumps(wheel.name),
        '"__WHEEL_B64__"': json.dumps(base64.b64encode(wheel.read_bytes()).decode()),
        '"__PARAMS_TOML__"': json.dumps(params_path.read_text(encoding="utf-8")),
        '"__ENV_JSON__"': json.dumps(json.dumps(public_env(category))),
        '"__REQUIREMENTS__"': json.dumps(REQUIREMENTS[job]),
    }
    for placeholder, value in replacements.items():
        source = source.replace(placeholder, value)
    return source


def sources_for(job: str, owner: str, category: str) -> list[str]:
    """Outputs of other kernels mounted under /kaggle/input (e.g. embeddings for SASRec)."""
    sources: list[str] = []
    for source_job in KERNEL_SOURCES.get(job, []):
        sources.append(f"{owner}/{kernel_slug(source_job, category)}")
    return sources


def metadata(job: str, owner: str, category: str) -> dict[str, object]:
    """Kaggle kernel-metadata.json content: private, GPU and internet enabled."""
    return {
        "id": f"{owner}/{kernel_slug(job, category)}",
        "title": kernel_slug(job, category),
        "code_file": "kernel.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": sources_for(job, owner, category),
    }


def write_kernel(job: str, owner: str, settings: Settings) -> Path:
    """Write kaggle/<job>/build/<category>/{kernel.py, kernel-metadata.json}."""
    out_dir = build_dir(job, settings.category)
    wheel = build_wheel(out_dir / "dist")
    (out_dir / "kernel.py").write_text(
        render(job, wheel, settings.params_path, settings.category), encoding="utf-8"
    )
    meta_path = out_dir / "kernel-metadata.json"
    meta_path.write_text(json.dumps(metadata(job, owner, settings.category), indent=2) + "\n")
    return out_dir


def main() -> None:
    """Build the kernel of one job for one category."""
    parser = category_parser(__doc__)
    parser.add_argument("job", choices=sorted(REQUIREMENTS))
    parser.add_argument("--owner", default=None, help="Kaggle username (default KAGGLE_USERNAME)")
    args = parser.parse_args()
    settings = load_settings(category=args.category)
    owner = kaggle_owner(args.owner)
    if not owner:
        parser.error("set KAGGLE_USERNAME or pass --owner")
    out_dir = write_kernel(args.job, owner, settings)
    size = (out_dir / "kernel.py").stat().st_size / 1e3
    print(f"Kernel {owner}/{kernel_slug(args.job, settings.category)} ready in {out_dir}")
    print(f"({size:.0f} kB) push it with: kaggle kernels push -p {out_dir}")


if __name__ == "__main__":
    main()
