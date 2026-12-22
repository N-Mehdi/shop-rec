"""Simple drift detection between two periods: recommended categories and score distributions."""

import math
from collections import Counter
from collections.abc import Iterable

import numpy as np

EPSILON = 1e-4


def distribution(values: Iterable[str]) -> dict[str, float]:
    """Share of each value."""
    counts = Counter(values)
    total = sum(counts.values())
    shares: dict[str, float] = {}
    for key, count in counts.items():
        shares[key] = count / total
    return shares


def psi(reference: dict[str, float], current: dict[str, float]) -> float:
    """Population stability index; < 0.1 stable, 0.1-0.2 moderate, > 0.2 significant shift."""
    total = 0.0
    for key in set(reference) | set(current):
        expected = max(reference.get(key, 0.0), EPSILON)
        actual = max(current.get(key, 0.0), EPSILON)
        total += (actual - expected) * math.log(actual / expected)
    return total


def js_distance(reference: dict[str, float], current: dict[str, float]) -> float:
    """Jensen-Shannon distance (base 2, in [0, 1])."""
    keys = sorted(set(reference) | set(current))
    p = _vector(reference, keys)
    q = _vector(current, keys)
    m = (p + q) / 2
    return float(math.sqrt(max((_kl(p, m) + _kl(q, m)) / 2, 0.0)))


def _vector(shares: dict[str, float], keys: list[str]) -> np.ndarray:
    """Shares aligned on `keys`."""
    values: list[float] = []
    for key in keys:
        values.append(shares.get(key, 0.0))
    return np.asarray(values, dtype=np.float64)


def _kl(p: np.ndarray, q: np.ndarray) -> float:
    """Kullback-Leibler divergence in bits, ignoring zero entries of p."""
    mask = p > 0
    return float(np.sum(p[mask] * np.log2(p[mask] / q[mask])))


def binned(scores: list[float], edges: np.ndarray) -> dict[str, float]:
    """Distribution of scores over fixed bins (edges taken from the reference period)."""
    clipped = np.clip(np.asarray(scores, dtype=np.float64), edges[0], edges[-1])
    counts, _ = np.histogram(clipped, bins=edges)
    shares: dict[str, float] = {}
    for index, count in enumerate(counts):
        shares[f"bin{index}"] = count / max(len(scores), 1)
    return shares


def score_drift(reference: list[float], current: list[float], bins: int) -> dict[str, float]:
    """PSI on reference-quantile bins and the two-sample Kolmogorov-Smirnov statistic."""
    from scipy.stats import ks_2samp

    edges = np.unique(np.quantile(np.asarray(reference), np.linspace(0, 1, bins + 1)))
    statistic = ks_2samp(reference, current).statistic
    return {
        "psi": psi(binned(reference, edges), binned(current, edges)),
        "ks": float(statistic),
        "reference_mean": float(np.mean(reference)),
        "current_mean": float(np.mean(current)),
    }


def category_drift(reference: list[str], current: list[str]) -> dict[str, float]:
    """PSI and Jensen-Shannon distance between two category distributions."""
    ref = distribution(reference)
    cur = distribution(current)
    return {"psi": psi(ref, cur), "js": js_distance(ref, cur)}
