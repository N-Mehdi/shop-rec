import polars as pl

from shoprec.data.split import build_eval_users, rerank_split, temporal_split


def test_split_has_no_temporal_leakage(interactions, cutoff):
    split = temporal_split(interactions, cutoff)
    assert split.train["timestamp"].max() < cutoff
    assert split.test["timestamp"].min() >= cutoff
    assert split.train.height + split.test.height == interactions.height
    keys = ["user_id", "item_id", "timestamp"]
    assert split.train.join(split.test, on=keys, how="inner").height == 0


def test_event_on_cutoff_goes_to_test(interactions, cutoff):
    split = temporal_split(interactions, cutoff)
    on_cutoff = split.test.filter(pl.col("timestamp") == cutoff)
    assert on_cutoff.height == 1


def test_eval_users_keep_only_users_with_history(interactions, cutoff):
    users = build_eval_users(temporal_split(interactions, cutoff))
    ids = []
    for user in users:
        ids.append(user.user_id)
    assert ids == ["u1", "u2", "u5"]  # u3 has no test event, u4 no train history
    u1 = users[0]
    assert u1.history == ["a", "b"]
    assert u1.targets == {"c"}
    for user in users:
        for time in user.history_times:
            assert time < cutoff


def test_rerank_split_windows_are_disjoint(interactions, cutoff):
    fit, test = rerank_split(interactions, cutoff, window_days=200)
    assert fit.train["timestamp"].max() < fit.cutoff
    assert fit.test["timestamp"].min() >= fit.cutoff
    assert fit.test["timestamp"].max() < cutoff
    assert test.cutoff == cutoff
