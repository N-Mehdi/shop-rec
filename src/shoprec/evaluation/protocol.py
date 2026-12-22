"""Evaluation protocol: overall metrics and metrics restricted to new products."""

from typing import Protocol

from shoprec.data.split import EvalUser
from shoprec.evaluation.metrics import catalog_coverage, ndcg_at_k, recall_at_k


class Recommender(Protocol):
    """Anything that ranks items for a user given their history."""

    def recommend(self, user: EvalUser, k: int) -> list[str]:
        """Return the top-k item ids for the user, excluding items already in the history."""
        ...


def _mean(values: list[float]) -> float:
    """Arithmetic mean, 0 for an empty list."""
    if not values:
        return 0.0
    return sum(values) / len(values)


def evaluate_lists(
    users: list[EvalUser],
    recommendations: dict[str, list[str]],
    train_items: set[str],
    catalog_size: int,
    k: int,
) -> dict[str, float]:
    """Recall@k, nDCG@k and coverage, plus the same metrics on new and on warm products only."""
    recalls: list[float] = []
    ndcgs: list[float] = []
    new_recalls: list[float] = []
    new_ndcgs: list[float] = []
    warm_recalls: list[float] = []
    warm_ndcgs: list[float] = []
    hit_users = 0
    for user in users:
        recommended = recommendations[user.user_id]
        recalls.append(recall_at_k(recommended, user.targets, k))
        if recalls[-1] > 0:
            hit_users += 1
        ndcgs.append(ndcg_at_k(recommended, user.targets, k))
        warm_targets = user.targets & train_items
        if warm_targets:
            warm_recalls.append(recall_at_k(recommended, warm_targets, k))
            warm_ndcgs.append(ndcg_at_k(recommended, warm_targets, k))
        new_targets = user.targets - train_items
        if new_targets:
            new_recalls.append(recall_at_k(recommended, new_targets, k))
            new_ndcgs.append(ndcg_at_k(recommended, new_targets, k))
    return {
        f"recall@{k}": _mean(recalls),
        f"ndcg@{k}": _mean(ndcgs),
        f"coverage@{k}": catalog_coverage(recommendations.values(), catalog_size, k),
        f"new_recall@{k}": _mean(new_recalls),
        f"new_ndcg@{k}": _mean(new_ndcgs),
        f"warm_recall@{k}": _mean(warm_recalls),
        f"warm_ndcg@{k}": _mean(warm_ndcgs),
        "n_users": float(len(users)),
        "hit_users": float(hit_users),
        "n_users_new": float(len(new_recalls)),
    }


def recommend_all(model: Recommender, users: list[EvalUser], k: int) -> dict[str, list[str]]:
    """Run a recommender on every evaluation user."""
    recommendations: dict[str, list[str]] = {}
    for user in users:
        recommendations[user.user_id] = model.recommend(user, k)
    return recommendations


def evaluate_model(
    model: Recommender,
    users: list[EvalUser],
    train_items: set[str],
    catalog_size: int,
    k: int,
) -> tuple[dict[str, float], dict[str, list[str]]]:
    """Generate recommendations for every user and score them."""
    recommendations = recommend_all(model, users, k)
    metrics = evaluate_lists(users, recommendations, train_items, catalog_size, k)
    return metrics, recommendations
