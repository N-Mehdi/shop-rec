"""Weights & Biases helpers: one run per experiment, offline when no API key is set."""

import os
from pathlib import Path
from typing import Any

from shoprec.config import Settings


def init_run(settings: Settings, job_type: str, name: str, config: dict[str, Any]) -> Any:
    """Start a W&B run carrying the category, cutoff and seed in its config."""
    import wandb

    if not os.environ.get("WANDB_API_KEY") and not os.environ.get("WANDB_MODE"):
        os.environ["WANDB_MODE"] = "offline"
    full_config = dict(config)
    full_config["category"] = settings.category
    full_config["cutoff"] = settings.cutoff.date().isoformat()
    full_config["seed"] = settings.seed
    return wandb.init(
        project=settings.wandb_project,
        job_type=job_type,
        name=name,
        config=full_config,
        dir=str(settings.data_dir),
        reinit="finish_previous",
    )


def log_artifact(
    run: Any, path: Path, name: str, artifact_type: str, metadata: dict[str, Any]
) -> None:
    """Version a file or folder as a W&B artifact."""
    import wandb

    artifact = wandb.Artifact(name=name, type=artifact_type, metadata=metadata)
    if path.is_dir():
        artifact.add_dir(str(path))
    else:
        artifact.add_file(str(path))
    run.log_artifact(artifact)
