"""GPU jobs runnable both locally (CPU, --sample) and inside a Kaggle kernel."""

import copy
import json
import os
import time
from datetime import timedelta
from pathlib import Path
from typing import Any

import polars as pl

from shoprec.config import Settings, resolve_device
from shoprec.data.download import download_raw
from shoprec.data.prepare import load_interactions, load_items
from shoprec.models.embeddings import compute_embeddings, save_embeddings
from shoprec.utils import get_logger, set_seed

LOGGER = get_logger(__name__)


def ensure_interactions(settings: Settings) -> pl.DataFrame:
    """Return the interactions table, downloading and parsing the 5-core ratings if needed."""
    path = settings.processed_dir / "interactions.parquet"
    if path.exists():
        return pl.read_parquet(path)
    token = os.environ.get("HF_TOKEN") or None
    raw = download_raw(
        settings.hf_dataset, settings.category, settings.raw_dir, token, ("ratings",)
    )
    interactions = load_interactions(raw["ratings"])
    path.parent.mkdir(parents=True, exist_ok=True)
    interactions.write_parquet(path)
    return interactions


def ensure_items(settings: Settings) -> pl.DataFrame:
    """Return the items table (5-core catalog), downloading and parsing the metadata if needed."""
    path = settings.processed_dir / "items.parquet"
    if path.exists():
        return pl.read_parquet(path)
    keep = set(ensure_interactions(settings)["item_id"].unique().to_list())
    token = os.environ.get("HF_TOKEN") or None
    raw = download_raw(settings.hf_dataset, settings.category, settings.raw_dir, token, ("meta",))
    items = load_items(raw["meta"], keep)
    path.parent.mkdir(parents=True, exist_ok=True)
    items.write_parquet(path)
    return items


def write_manifest(out_dir: Path, manifest: dict[str, Any]) -> None:
    """Write a JSON manifest describing the job outputs."""
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))


def maybe_log_artifact(
    settings: Settings, out_dir: Path, name: str, kind: str, meta: dict[str, Any]
) -> None:
    """Version the outputs in W&B when an API key is set (otherwise the fetch script does it)."""
    if not os.environ.get("WANDB_API_KEY"):
        LOGGER.info(
            "No WANDB_API_KEY: skipping artifact upload (use scripts/fetch_kaggle_output.py)"
        )
        return
    from shoprec.tracking import init_run, log_artifact

    run = init_run(settings, job_type=kind, name=name, config=meta)
    log_artifact(run, out_dir, name, kind, meta)
    run.finish()


def run_embeddings(settings: Settings, params: dict[str, Any], sample: bool, out_dir: Path) -> Path:
    """Compute catalog embeddings (or a sample of them) and save them in `out_dir`."""
    set_seed(settings.seed)
    device = resolve_device(settings.device)
    items = ensure_items(settings)
    if sample:
        items = items.sample(n=params["embeddings"]["sample_items"], seed=settings.seed)
    started = time.perf_counter()
    embeddings = compute_embeddings(items, params, device)
    save_embeddings(embeddings, out_dir)
    manifest = {
        "category": settings.category,
        "items": len(embeddings.item_ids),
        "with_image": int(embeddings.has_image.sum()),
        "device": device,
        "seconds": round(time.perf_counter() - started, 1),
        "sample": sample,
        "params": params["embeddings"],
    }
    write_manifest(out_dir, manifest)
    LOGGER.info("Embeddings done: %s", manifest)
    name = f"embeddings-{settings.category}" + ("-sample" if sample else "")
    maybe_log_artifact(settings, out_dir, name, "embeddings", manifest)
    return out_dir


def sasrec_config(params: dict[str, Any]) -> "Any":
    """Training hyperparameters from params.toml."""
    from shoprec.models.sasrec import SasrecConfig

    section = params["sasrec"]
    return SasrecConfig(
        max_len=section["max_len"],
        hidden_dim=section["hidden_dim"],
        num_blocks=section["num_blocks"],
        num_heads=section["num_heads"],
        dropout=section["dropout"],
        lr=section["lr"],
        weight_decay=section["weight_decay"],
        batch_size=section["batch_size"],
        epochs=section["epochs"],
        patience=section["patience"],
    )


def sample_users(interactions: pl.DataFrame, count: int, seed: int) -> pl.DataFrame:
    """Keep the interactions of `count` random users (for CPU smoke tests)."""
    users = interactions.select("user_id").unique().sort("user_id")
    chosen = users.sample(n=min(count, users.height), seed=seed)
    return interactions.join(chosen, on="user_id", how="semi")


def sasrec_grid(params: dict[str, Any], sample: bool) -> list[dict[str, Any]]:
    """Phase-1 variants: training-history window x content initialisation (0 days = all)."""
    section = params["sasrec"]
    grid: list[dict[str, Any]] = []
    for since_days in section["grid_since_days"]:
        for content in section["grid_content_init"]:
            grid.append({"since_days": since_days or None, "content_init": content})
    return grid[-2:] if sample else grid


def embeddings_dir(settings: Settings) -> Path:
    """Folder of the catalog embeddings (EMBEDDINGS_DIR, else MODELS_DIR/<category>/embeddings)."""
    configured = os.environ.get("EMBEDDINGS_DIR")
    if configured:
        return Path(configured)
    return settings.category_models_dir / "embeddings"


def content_initialiser(settings: Settings, vocab: Any) -> Any:
    """Callback that initialises SASRec item embeddings from the text embeddings (PCA)."""
    from shoprec.models.embeddings import load_embeddings
    from shoprec.models.sasrec import content_init

    embeddings = load_embeddings(embeddings_dir(settings))

    def initialise(model: Any) -> None:
        """Copy projected text vectors into the item embedding table."""
        count = content_init(model, vocab, embeddings.item_ids, embeddings.text)
        LOGGER.info("Content-initialised %d of %d item embeddings", count, len(vocab.items))

    return initialise


def run_sasrec(settings: Settings, params: dict[str, Any], sample: bool, out_dir: Path) -> Path:
    """Phase 1: grid with early stopping before cutoff-window; phase 2: refit best before cutoff."""
    from shoprec.data.split import build_eval_users, sample_eval_users, temporal_split
    from shoprec.models.popularity import PopularityRecommender
    from shoprec.models.sasrec import build_sequences, fit_sasrec, save_checkpoint

    set_seed(settings.seed)
    device = resolve_device(settings.device)
    section = params["sasrec"]
    k = params["eval"]["k"]
    interactions = ensure_interactions(settings)
    max_epochs = section["epochs"]
    if sample:
        interactions = sample_users(interactions, section["sample_users"], settings.seed)
        max_epochs = section["sample_epochs"]
    val_cutoff = settings.cutoff - timedelta(days=params["split"]["rerank_window_days"])
    val_split = temporal_split(interactions, val_cutoff, settings.cutoff)
    validation = {
        "users": sample_eval_users(
            build_eval_users(val_split), params["eval"]["max_users"], settings.seed
        ),
        "items": set(val_split.train["item_id"].unique().to_list()),
        "fallback": PopularityRecommender(params["popularity"]["recent_window_days"])
        .fit(val_split.train, val_cutoff)
        .ranking,
    }
    started = time.perf_counter()
    trials: list[dict[str, Any]] = []
    best: dict[str, Any] = {"score": -1.0}
    for variant in sasrec_grid(params, sample):
        config = sasrec_config(params)
        vocab, sequences = build_sequences(
            interactions, val_cutoff, section["min_length"], since_days=variant["since_days"]
        )
        init = content_initialiser(settings, vocab) if variant["content_init"] else None
        trial = early_stopped_fit(
            sequences, vocab, config, validation, settings.seed, device, max_epochs, k, init
        )
        LOGGER.info(
            "Variant %s: %d sequences, best epoch %d, val ndcg@%d=%.4f",
            variant,
            len(sequences),
            trial["best_epoch"],
            k,
            trial["score"],
        )
        trials.append(
            {
                **variant,
                "sequences": len(sequences),
                "best_epoch": trial["best_epoch"],
                f"val_ndcg@{k}": trial["score"],
                "curve": trial["curve"],
            }
        )
        if trial["score"] > best["score"]:
            best = {**trial, "variant": variant, "config": config, "vocab": vocab}
    extra = {
        "cutoff": val_cutoff.isoformat(),
        "best_epoch": best["best_epoch"],
        f"val_ndcg@{k}": best["score"],
        **best["variant"],
    }
    save_checkpoint(out_dir / "sasrec_val.pt", best["model"], best["vocab"], best["config"], extra)
    full_vocab, full_sequences = build_sequences(
        interactions,
        settings.cutoff,
        section["min_length"],
        since_days=best["variant"]["since_days"],
    )
    LOGGER.info(
        "Phase 2: %d sequences, %d items, %d epochs",
        len(full_sequences),
        len(full_vocab.items),
        best["best_epoch"],
    )
    full_init = None
    if best["variant"]["content_init"]:
        full_init = content_initialiser(settings, full_vocab)
    full_model, full_curve = fit_sasrec(
        full_sequences,
        full_vocab,
        best["config"],
        settings.seed,
        device,
        best["best_epoch"],
        init=full_init,
    )
    save_checkpoint(
        out_dir / "sasrec_full.pt",
        full_model,
        full_vocab,
        best["config"],
        {"cutoff": settings.cutoff.isoformat(), "epochs": best["best_epoch"], **best["variant"]},
    )
    manifest = {
        "category": settings.category,
        "device": device,
        "sample": sample,
        "seconds": round(time.perf_counter() - started, 1),
        "best_variant": best["variant"],
        "best_epoch": best["best_epoch"],
        f"best_val_ndcg@{k}": best["score"],
        "epochs_trained": len(best["curve"]),
        "sequences": len(full_sequences),
        "vocabulary": len(full_vocab.items),
        "params": section,
        "trials": trials,
        "curve": best["curve"],
        "full_curve": full_curve,
    }
    write_manifest(out_dir, manifest)
    name = f"sasrec-{settings.category}" + ("-sample" if sample else "")
    maybe_log_artifact(settings, out_dir, name, "model", manifest)
    return out_dir


def early_stopped_fit(
    sequences: list[list[str]],
    vocab: Any,
    config: Any,
    validation: dict[str, Any],
    seed: int,
    device: str,
    max_epochs: int,
    k: int,
    init: Any = None,
) -> dict[str, Any]:
    """Train with early stopping on validation nDCG@k; returns the best model and its curve."""
    from shoprec.evaluation.protocol import evaluate_lists
    from shoprec.models.sasrec import SasrecRecommender, fit_sasrec

    users = validation["users"]
    state: dict[str, Any] = {"score": -1.0, "best_epoch": 0, "bad": 0, "weights": None, "curve": []}

    def on_epoch(epoch: int, model: Any, loss: float) -> bool:
        """Score validation users, keep the best weights, stop after `patience` bad epochs."""
        recommender = SasrecRecommender(model, vocab, validation["fallback"], device)
        lists = recommender.recommend_batch(users, k)
        metrics = evaluate_lists(users, lists, validation["items"], len(vocab.items), k)
        model.train()
        score = metrics[f"ndcg@{k}"]
        state["curve"].append(
            {
                "epoch": epoch,
                "loss": loss,
                f"val_ndcg@{k}": score,
                f"val_recall@{k}": metrics[f"recall@{k}"],
            }
        )
        LOGGER.info("epoch %d loss %.4f val ndcg@%d=%.4f", epoch, loss, k, score)
        if score > state["score"]:
            state.update(score=score, best_epoch=epoch, bad=0)
            state["weights"] = copy.deepcopy(model.state_dict())
            return False
        state["bad"] += 1
        return state["bad"] >= config.patience

    model, _ = fit_sasrec(sequences, vocab, config, seed, device, max_epochs, on_epoch, init)
    model.load_state_dict(state["weights"])
    state["model"] = model
    return state


JOBS = {"embeddings": run_embeddings, "sasrec": run_sasrec}
