"""Candidate tables of the whole system at a given cutoff (reranker training, test, drift)."""

from datetime import datetime
from typing import Any

import polars as pl

from shoprec.config import Settings
from shoprec.features.candidates import CandidateBuilder, Sources
from shoprec.models.embeddings import ItemEmbeddings
from shoprec.models.reranker import candidate_recall
from shoprec.pipeline import Context, context_at
from shoprec.system import build_sources
from shoprec.utils import get_logger

LOGGER = get_logger(__name__)


def candidates_at(
    settings: Settings,
    params: dict[str, Any],
    tables: tuple[pl.DataFrame, pl.DataFrame],
    embeddings: ItemEmbeddings,
    cutoff: datetime,
    end: datetime | None,
    checkpoint: str,
) -> tuple[Context, Sources, pl.DataFrame]:
    """Fit the sources before `cutoff` and build labelled candidates for users of [cutoff, end)."""
    interactions, items = tables
    context = context_at(settings, params, tables, cutoff, end)
    sasrec_path = settings.category_models_dir / "sasrec" / checkpoint
    sources = build_sources(
        interactions,
        items,
        embeddings,
        cutoff,
        params,
        sasrec_path,
        settings.device,
        settings.metrics_path,
    )
    builder = CandidateBuilder(
        sources, params["reranker"]["candidates_per_source"], params["similar"]["history_items"]
    )
    frame = builder.build(context.users, with_labels=True)
    LOGGER.info(
        "Candidates at %s: %d rows, %d users, candidate recall=%.3f",
        cutoff.date(),
        frame.height,
        frame["user_id"].n_unique(),
        candidate_recall(frame, context.users),
    )
    return context, sources, frame
