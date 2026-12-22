import math

from shoprec.data.split import build_eval_users, temporal_split
from shoprec.features.candidates import FEATURES, CandidateBuilder
from shoprec.models.reranker import candidate_recall, rank_candidates, train_reranker
from shoprec.system import build_sources
from tests import tiny_world as world


def _builder(tmp_path, cutoff):
    results = tmp_path / "metrics.json"
    world.write_results(results)
    sources = build_sources(
        world.interactions_table(),
        world.items_table(),
        world.embeddings(),
        cutoff,
        world.params(),
        None,
        "cpu",
        results,
    )
    return CandidateBuilder(sources, per_source=10, history_items=3), sources


def test_candidates_have_all_features_and_exclude_history(tmp_path):
    builder, _ = _builder(tmp_path, world.FIT_CUTOFF)
    users = build_eval_users(temporal_split(world.interactions_table(), world.FIT_CUTOFF))
    frame = builder.build(users, with_labels=True)
    for name in [*FEATURES, "user_id", "item_id", "label"]:
        assert name in frame.columns
    for user in users[:10]:
        pool = set(frame.filter(frame["user_id"] == user.user_id)["item_id"].to_list())
        assert not pool & set(user.history)
    assert 0 < candidate_recall(frame, users) <= 1


def test_features_only_use_the_past(tmp_path):
    builder, sources = _builder(tmp_path, world.FIT_CUTOFF)
    for item, last_sale in sources.item_last_sale.items():
        assert last_sale < world.FIT_CUTOFF, item
    users = build_eval_users(temporal_split(world.interactions_table(), world.FIT_CUTOFF))
    frame = builder.build(users[:5], with_labels=False)
    for value in frame["item_last_sale_days"].to_list():
        assert math.isnan(value) or value > 0


def test_reranker_trains_and_ranks(tmp_path):
    builder, _ = _builder(tmp_path, world.FIT_CUTOFF)
    users = build_eval_users(temporal_split(world.interactions_table(), world.FIT_CUTOFF))
    frame = builder.build(users, with_labels=True)
    booster = train_reranker(frame, FEATURES, world.params()["reranker"], seed=0, k=5)
    lists = rank_candidates(booster, frame, FEATURES, k=5)
    assert len(lists) == frame["user_id"].n_unique()
    for items in lists.values():
        assert len(items) <= 5 and len(set(items)) == len(items)
