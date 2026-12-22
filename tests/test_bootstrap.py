import numpy as np

from shoprec.data.split import EvalUser
from shoprec.evaluation.bootstrap import paired_bootstrap, per_user_ndcg


def test_identical_models_have_zero_difference():
    values = np.linspace(0, 1, 50)
    mean, low, high = paired_bootstrap(values, values, samples=200, seed=0)
    assert mean == 0 and low == 0 and high == 0


def test_clear_improvement_excludes_zero():
    rng = np.random.default_rng(0)
    base = rng.random(500)
    mean, low, _ = paired_bootstrap(base + 0.1, base, samples=500, seed=0)
    assert low > 0 and abs(mean - 0.1) < 1e-9


def test_per_user_ndcg_follows_user_order():
    users = [EvalUser("a", [], [], {"x"}), EvalUser("b", [], [], {"y"})]
    values = per_user_ndcg(users, {"a": ["x"], "b": ["z"]}, k=1)
    assert values.tolist() == [1.0, 0.0]
