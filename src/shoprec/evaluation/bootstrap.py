"""Paired bootstrap confidence interval of a metric difference between two models."""

import numpy as np

from shoprec.data.split import EvalUser
from shoprec.evaluation.metrics import ndcg_at_k


def per_user_ndcg(users: list[EvalUser], lists: dict[str, list[str]], k: int) -> np.ndarray:
    """nDCG@k of every user, in the order of `users`."""
    values: list[float] = []
    for user in users:
        values.append(ndcg_at_k(lists[user.user_id], user.targets, k))
    return np.asarray(values)


def paired_bootstrap(
    first: np.ndarray, second: np.ndarray, samples: int, seed: int
) -> tuple[float, float, float]:
    """Mean difference (first - second) and its 95% percentile interval over resampled users."""
    rng = np.random.default_rng(seed)
    differences = first - second
    means = np.empty(samples)
    for index in range(samples):
        means[index] = differences[rng.integers(0, len(differences), len(differences))].mean()
    low, high = np.percentile(means, [2.5, 97.5])
    return float(differences.mean()), float(low), float(high)
