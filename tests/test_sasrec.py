from datetime import datetime

import polars as pl
import torch

from shoprec.data.split import EvalUser
from shoprec.models.sasrec import (
    SASRec,
    SasrecConfig,
    SasrecRecommender,
    Vocabulary,
    build_sequences,
    fit_sasrec,
    left_pad,
    load_checkpoint,
    save_checkpoint,
    training_tensors,
)

CONFIG = SasrecConfig(
    max_len=4,
    hidden_dim=16,
    num_blocks=1,
    num_heads=2,
    dropout=0.0,
    lr=0.01,
    weight_decay=0.0,
    batch_size=8,
    epochs=60,
    patience=5,
)


def test_left_pad_and_training_tensors():
    vocab = Vocabulary(["a", "b", "c"])
    assert left_pad([1, 2], 4) == [0, 0, 1, 2]
    assert left_pad([1, 2, 3, 1, 2], 3) == [3, 1, 2]
    inputs, targets = training_tensors([["a", "b", "c"]], vocab, max_len=4)
    assert inputs.tolist() == [[0, 0, 1, 2]]
    assert targets.tolist() == [[0, 0, 2, 3]]


def test_mask_is_causal_and_padding_safe():
    model = SASRec(n_items=3, max_len=4, hidden=8, blocks=1, heads=2, dropout=0.0)
    seq = torch.tensor([[0, 0, 1, 2]])
    mask = model.attention_mask(seq)[0]
    assert torch.isinf(mask[3, 0]) and torch.isinf(mask[2, 3])  # pad key and future key hidden
    assert mask[3, 2] == 0 and mask[0, 0] == 0  # past item visible, pad query sees itself
    output = model(seq)
    assert output.shape == (1, 4, 8)
    assert not torch.isnan(output).any()


def test_sasrec_learns_a_deterministic_sequence():
    sequences = []
    for _ in range(20):
        sequences.append(["a", "b", "c"])
        sequences.append(["x", "y", "z"])
    vocab = Vocabulary(["a", "b", "c", "x", "y", "z"])
    model, history = fit_sasrec(sequences, vocab, CONFIG, seed=0, device="cpu", epochs=60)
    assert history[-1]["loss"] < history[0]["loss"]
    recommender = SasrecRecommender(model, vocab, fallback=["a"], device="cpu")
    assert recommender.recommend(EvalUser("u", ["a", "b"], [], {"c"}), 1) == ["c"]
    assert recommender.recommend(EvalUser("v", ["x", "y"], [], {"z"}), 1) == ["z"]
    # unknown history falls back to popularity
    assert recommender.recommend(EvalUser("w", ["unknown"], [], {"a"}), 1) == ["a"]


def test_build_sequences_ignores_future_and_short_users():
    frame = pl.DataFrame(
        {
            "user_id": ["u", "u", "u", "v"],
            "item_id": ["a", "b", "late", "c"],
            "timestamp": [
                datetime(2021, 1, 1),
                datetime(2021, 2, 1),
                datetime(2022, 2, 1),
                datetime(2021, 3, 1),
            ],
        }
    )
    vocab, sequences = build_sequences(frame, datetime(2022, 1, 1), min_length=2)
    assert sequences == [["a", "b"]]
    assert "late" not in vocab.index


def test_checkpoint_roundtrip(tmp_path):
    vocab = Vocabulary(["a", "b"])
    model = SASRec(2, CONFIG.max_len, CONFIG.hidden_dim, CONFIG.num_blocks, CONFIG.num_heads, 0.0)
    save_checkpoint(tmp_path / "m.pt", model, vocab, CONFIG, {"best_epoch": 3})
    loaded, loaded_vocab, extra = load_checkpoint(tmp_path / "m.pt", "cpu")
    assert loaded_vocab.items == ["a", "b"] and extra["best_epoch"] == 3
    seq = torch.tensor([[0, 0, 1, 2]])
    model.eval()
    assert torch.allclose(model(seq), loaded(seq))
