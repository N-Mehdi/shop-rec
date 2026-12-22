import pytest

from shoprec.data.split import EvalUser
from shoprec.evaluation.protocol import evaluate_lists


def test_new_item_metrics_use_only_new_targets():
    users = [
        EvalUser("u1", ["a"], [], {"b", "new"}),
        EvalUser("u2", ["a"], [], {"c"}),
    ]
    recs = {"u1": ["new", "x"], "u2": ["c", "x"]}
    metrics = evaluate_lists(users, recs, train_items={"a", "b", "c"}, catalog_size=10, k=2)
    assert metrics["recall@2"] == pytest.approx((0.5 + 1.0) / 2)
    assert metrics["new_recall@2"] == pytest.approx(1.0)
    assert metrics["n_users_new"] == 1
    assert metrics["coverage@2"] == pytest.approx(0.3)
