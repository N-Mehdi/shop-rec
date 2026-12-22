"""SASRec (self-attentive sequential recommendation) trained with full-catalog cross-entropy."""

import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch
from torch import nn

from shoprec.data.split import EvalUser
from shoprec.models.base import fill_with
from shoprec.utils import get_logger

LOGGER = get_logger(__name__)


class SASRec(nn.Module):
    """Causal transformer over item sequences; item embeddings are shared with the output layer."""

    def __init__(self, n_items: int, max_len: int, hidden: int, blocks: int, heads: int,
                 dropout: float) -> None:
        """Build embeddings and the transformer encoder (index 0 is padding)."""
        super().__init__()
        self.max_len = max_len
        self.heads = heads
        self.item_emb = nn.Embedding(n_items + 1, hidden, padding_idx=0)
        self.pos_emb = nn.Embedding(max_len, hidden)
        self.dropout = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(hidden, heads, dim_feedforward=hidden * 2, dropout=dropout,
                                           batch_first=True, norm_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, blocks, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(hidden)
        nn.init.normal_(self.item_emb.weight, std=0.02)
        nn.init.normal_(self.pos_emb.weight, std=0.02)
        with torch.no_grad():
            self.item_emb.weight[0].zero_()

    def attention_mask(self, seq: torch.Tensor) -> torch.Tensor:
        """Causal mask that also hides padding keys; every query may see itself (no empty row)."""
        length = seq.shape[1]
        causal = torch.ones(length, length, dtype=torch.bool, device=seq.device).tril()
        keys = (seq != 0).unsqueeze(1)
        allowed = causal.unsqueeze(0) & keys
        allowed = allowed | torch.eye(length, dtype=torch.bool, device=seq.device).unsqueeze(0)
        blocked = ~allowed.repeat_interleave(self.heads, dim=0)
        mask = torch.zeros(blocked.shape, device=seq.device)
        return mask.masked_fill(blocked, float("-inf"))

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        """Hidden state at every position of left-padded sequences (B, L) -> (B, L, H)."""
        positions = torch.arange(seq.shape[1], device=seq.device)
        x = self.item_emb(seq) + self.pos_emb(positions)
        x = self.dropout(x) * (seq != 0).unsqueeze(-1)
        return self.norm(self.encoder(x, mask=self.attention_mask(seq)))

    def item_scores(self, hidden: torch.Tensor) -> torch.Tensor:
        """Dot product of hidden states with every item embedding (padding excluded)."""
        return hidden @ self.item_emb.weight[1:].T


@dataclass
class Vocabulary:
    """Mapping between item ids and model indices (1-based, 0 = padding)."""

    items: list[str]
    index: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Build the reverse mapping."""
        for position, item in enumerate(self.items):
            self.index[item] = position + 1

    def encode(self, history: list[str]) -> list[int]:
        """Indices of the known items of a history."""
        encoded: list[int] = []
        for item in history:
            if item in self.index:
                encoded.append(self.index[item])
        return encoded


def build_sequences(
    train: pl.DataFrame,
    cutoff: Any,
    min_length: int,
    min_item_count: int = 1,
    since_days: int | None = None,
) -> tuple[Vocabulary, list[list[str]]]:
    """Vocabulary and user sequences built from interactions before the cutoff.

    Items bought fewer than `min_item_count` times are dropped; with `since_days`, a sequence is
    kept only if its last event falls within that many days before the cutoff.
    """
    past = train.filter(pl.col("timestamp") < cutoff)
    counts = past.group_by("item_id").len().filter(pl.col("len") >= min_item_count)
    vocab = Vocabulary(sorted(counts["item_id"].to_list()))
    past = past.join(counts.select("item_id"), on="item_id", how="semi")
    grouped = (
        past.sort(["user_id", "timestamp"])
        .group_by("user_id", maintain_order=True)
        .agg(pl.col("item_id"), pl.col("timestamp").max().alias("last"))
    )
    if since_days is not None:
        grouped = grouped.filter(pl.col("last") >= cutoff - timedelta(days=since_days))
    sequences: list[list[str]] = []
    for _, items, _ in grouped.iter_rows():
        if len(items) >= min_length:
            sequences.append(list(items))
    return vocab, sequences


def content_init(model: SASRec, vocab: Vocabulary, item_ids: list[str], vectors: np.ndarray) -> int:
    """Initialise item embeddings with the PCA projection of content vectors; returns items set."""
    rows: dict[str, int] = {}
    for position, item_id in enumerate(item_ids):
        rows[item_id] = position
    selected: list[int] = []
    targets: list[int] = []
    for position, item in enumerate(vocab.items):
        if item in rows:
            selected.append(rows[item])
            targets.append(position + 1)
    matrix = vectors[selected].astype(np.float32)
    matrix = matrix - matrix.mean(axis=0, keepdims=True)
    dim = model.item_emb.embedding_dim
    _, _, components = np.linalg.svd(matrix[: min(len(matrix), 20000)], full_matrices=False)
    projected = matrix @ components[:dim].T
    projected = projected / projected.std() * 0.02
    with torch.no_grad():
        weight = model.item_emb.weight
        weight[torch.tensor(targets)] = torch.tensor(projected, dtype=weight.dtype, device=weight.device)
    return len(targets)


def left_pad(indices: list[int], length: int) -> list[int]:
    """Keep the last `length` indices and pad on the left with zeros."""
    kept = indices[-length:]
    return [0] * (length - len(kept)) + kept


def training_tensors(sequences: list[list[str]], vocab: Vocabulary, max_len: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Inputs (s[:-1]) and next-item targets (s[1:]) of each sequence, left-padded."""
    inputs: list[list[int]] = []
    targets: list[list[int]] = []
    for sequence in sequences:
        encoded = vocab.encode(sequence)[-(max_len + 1) :]
        inputs.append(left_pad(encoded[:-1], max_len))
        targets.append(left_pad(encoded[1:], max_len))
    return torch.tensor(inputs, dtype=torch.long), torch.tensor(targets, dtype=torch.long)


@dataclass
class SasrecConfig:
    """Training hyperparameters."""

    max_len: int
    hidden_dim: int
    num_blocks: int
    num_heads: int
    dropout: float
    lr: float
    weight_decay: float
    batch_size: int
    epochs: int
    patience: int


def train_epoch(model: SASRec, inputs: torch.Tensor, targets: torch.Tensor,
                optimizer: torch.optim.Optimizer, batch_size: int, generator: torch.Generator,
                device: str) -> float:
    """One pass over shuffled sequences; returns the mean cross-entropy."""
    model.train()
    order = torch.randperm(len(inputs), generator=generator)
    total, count = 0.0, 0
    loss_fn = nn.CrossEntropyLoss()
    for start in range(0, len(order), batch_size):
        batch = order[start : start + batch_size]
        seq, target = inputs[batch].to(device), targets[batch].to(device)
        hidden = model(seq)
        valid = target != 0
        logits = model.item_scores(hidden[valid])
        loss = loss_fn(logits, target[valid] - 1)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item() * int(valid.sum())
        count += int(valid.sum())
    return total / max(count, 1)


class SasrecRecommender:
    """Wraps a trained SASRec model behind the common `recommend` interface."""

    def __init__(self, model: SASRec, vocab: Vocabulary, fallback: list[str], device: str) -> None:
        """Keep the model in eval mode on `device`."""
        self.model = model.to(device).eval()
        self.vocab = vocab
        self.fallback = fallback
        self.device = device

    def user_scores(self, histories: list[list[str]]) -> np.ndarray:
        """Scores of every vocabulary item for a batch of histories (rows of -inf when unknown)."""
        encoded: list[list[int]] = []
        for history in histories:
            encoded.append(left_pad(self.vocab.encode(history), self.model.max_len))
        seq = torch.tensor(encoded, dtype=torch.long, device=self.device)
        with torch.no_grad():
            hidden = self.model(seq)[:, -1, :]
            scores = self.model.item_scores(hidden)
        scores[seq[:, -1] == 0] = float("-inf")
        return scores.cpu().numpy()

    def score_items(self, history: list[str], item_ids: list[str]) -> list[float]:
        """SASRec score of given items for one history (NaN for unknown items or history)."""
        scores = self.user_scores([history])[0]
        values: list[float] = []
        for item in item_ids:
            position = self.vocab.index.get(item)
            value = float(scores[position - 1]) if position else math.nan
            values.append(value if math.isfinite(value) else math.nan)
        return values

    def recommend_batch(self, users: list[EvalUser], k: int) -> dict[str, list[str]]:
        """Top-k unseen items for many users at once (top-k taken on the model's device)."""
        results: dict[str, list[str]] = {}
        for start in range(0, len(users), 512):
            chunk = users[start : start + 512]
            for user, items in zip(chunk, self._top_batch(chunk, k), strict=True):
                results[user.user_id] = fill_with(items, self.fallback, set(user.history), k)
        return results

    def _top_batch(self, users: list[EvalUser], k: int) -> list[list[str]]:
        """Best unseen vocabulary items of each user (empty when the history is unknown)."""
        encoded: list[list[int]] = []
        rows: list[int] = []
        columns: list[int] = []
        for row, user in enumerate(users):
            indices = self.vocab.encode(user.history)
            encoded.append(left_pad(indices, self.model.max_len))
            for index in indices:
                rows.append(row)
                columns.append(index - 1)
        seq = torch.tensor(encoded, dtype=torch.long, device=self.device)
        with torch.no_grad():
            scores = self.model.item_scores(self.model(seq)[:, -1, :])
            row_index = torch.tensor(rows, dtype=torch.long, device=self.device)
            column_index = torch.tensor(columns, dtype=torch.long, device=self.device)
            scores[row_index, column_index] = float("-inf")
            take = min(k, scores.shape[1])
            values, positions = torch.topk(scores, take, dim=1)
        known = (seq[:, -1] != 0).cpu().numpy()
        values, positions = values.cpu().numpy(), positions.cpu().numpy()
        lists: list[list[str]] = []
        for row in range(len(users)):
            items: list[str] = []
            if known[row]:
                for value, position in zip(values[row], positions[row], strict=True):
                    if np.isfinite(value):
                        items.append(self.vocab.items[position])
            lists.append(items)
        return lists

    def recommend(self, user: EvalUser, k: int) -> list[str]:
        """Top-k unseen items for one user."""
        return self.recommend_batch([user], k)[user.user_id]


def fit_sasrec(
    sequences: list[list[str]],
    vocab: Vocabulary,
    config: SasrecConfig,
    seed: int,
    device: str,
    epochs: int,
    on_epoch: Callable[[int, SASRec, float], bool] | None = None,
    init: Callable[[SASRec], None] | None = None,
) -> tuple[SASRec, list[dict[str, float]]]:
    """Train for `epochs`; `init` may set initial weights, `on_epoch` may return True to stop."""
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    model = SASRec(len(vocab.items), config.max_len, config.hidden_dim, config.num_blocks,
                   config.num_heads, config.dropout).to(device)
    if init is not None:
        init(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    inputs, targets = training_tensors(sequences, vocab, config.max_len)
    history: list[dict[str, float]] = []
    for epoch in range(1, epochs + 1):
        started = time.perf_counter()
        loss = train_epoch(model, inputs, targets, optimizer, config.batch_size, generator, device)
        history.append({"epoch": epoch, "loss": loss, "seconds": time.perf_counter() - started})
        LOGGER.info("epoch %d loss %.4f", epoch, loss)
        if on_epoch is not None and on_epoch(epoch, model, loss):
            break
    return model, history


def save_checkpoint(path: Path, model: SASRec, vocab: Vocabulary, config: SasrecConfig,
                    extra: dict[str, Any]) -> None:
    """Save weights, vocabulary and hyperparameters in one file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "items": vocab.items,
                "config": config.__dict__, "extra": extra}, path)


def load_checkpoint(path: Path, device: str) -> tuple[SASRec, Vocabulary, dict[str, Any]]:
    """Rebuild a model saved with `save_checkpoint`."""
    payload = torch.load(path, map_location=device, weights_only=False)
    config = SasrecConfig(**payload["config"])
    vocab = Vocabulary(payload["items"])
    model = SASRec(len(vocab.items), config.max_len, config.hidden_dim, config.num_blocks,
                   config.num_heads, config.dropout)
    model.load_state_dict(payload["state_dict"])
    return model.to(device).eval(), vocab, payload["extra"]
