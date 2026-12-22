"""Product categories for monitoring: metadata category paths, or k-means on text embeddings."""

import re
from collections import Counter

import numpy as np

STOPWORDS = {
    "and",
    "for",
    "with",
    "the",
    "of",
    "a",
    "in",
    "to",
    "oz",
    "ml",
    "fl",
    "pack",
    "set",
    "pcs",
    "pieces",
    "piece",
    "count",
    "by",
    "on",
    "&",
    "x",
    "1",
    "2",
    "3",
    "4",
    "5",
    "6",
    "10",
    "12",
    "women",
    "men",
    "girls",
    "inch",
    "inches",
    "color",
    "size",
    "new",
    "from",
    "your",
    "you",
    "1.7",
    "3.4",
    "8",
    "16",
    "24",
    "100",
    "50",
    "ounce",
    "ounces",
    "kit",
    "pc",
    "is",
    "or",
}


def spherical_kmeans(
    vectors: np.ndarray, n_clusters: int, iterations: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Cluster L2-normalised vectors by cosine; returns (centroids, labels)."""
    rng = np.random.default_rng(seed)
    centroids = vectors[rng.choice(len(vectors), size=n_clusters, replace=False)].copy()
    labels = np.zeros(len(vectors), dtype=np.int64)
    for _ in range(iterations):
        labels = assign(vectors, centroids)
        for cluster in range(n_clusters):
            members = vectors[labels == cluster]
            if len(members) == 0:
                continue
            centre = members.mean(axis=0)
            centroids[cluster] = centre / max(float(np.linalg.norm(centre)), 1e-12)
    return centroids, assign(vectors, centroids)


def assign(vectors: np.ndarray, centroids: np.ndarray, chunk: int = 20000) -> np.ndarray:
    """Index of the closest centroid of each vector."""
    labels: list[np.ndarray] = []
    for start in range(0, len(vectors), chunk):
        labels.append(np.argmax(vectors[start : start + chunk] @ centroids.T, axis=1))
    return np.concatenate(labels)


def tokens(title: str) -> list[str]:
    """Lower-case word tokens of a title without stopwords and numbers."""
    words: list[str] = []
    for word in re.findall(r"[a-zA-Z]+", title.lower()):
        if len(word) > 2 and word not in STOPWORDS:
            words.append(word)
    return words


def cluster_names(titles: list[str], labels: np.ndarray, n_clusters: int, words: int) -> list[str]:
    """Name each cluster by its most distinctive frequent title words."""
    overall: Counter[str] = Counter()
    per_cluster: list[Counter[str]] = []
    for _ in range(n_clusters):
        per_cluster.append(Counter())
    for title, label in zip(titles, labels, strict=True):
        unique = set(tokens(title or ""))
        overall.update(unique)
        per_cluster[int(label)].update(unique)
    names: list[str] = []
    total = max(len(titles), 1)
    for cluster in range(n_clusters):
        size = max(int((labels == cluster).sum()), 1)
        scored: list[tuple[float, str]] = []
        for word, count in per_cluster[cluster].items():
            if count >= 5:
                lift = (count / size) / (overall[word] / total)
                scored.append((count / size * np.log1p(lift), word))
        scored.sort(reverse=True)
        chosen: list[str] = []
        for _, word in scored[:words]:
            chosen.append(word)
        names.append(" / ".join(chosen) if chosen else f"cluster {cluster}")
    return names


def metadata_paths(categories: list[list[str] | None], start: int, depth: int) -> list[str]:
    """Category path of each product between two levels ("" when the metadata has none)."""
    paths: list[str] = []
    for path in categories:
        parts: list[str] = []
        for part in (path or [])[start : start + depth]:
            parts.append(part)
        paths.append(" / ".join(parts))
    return paths


def coverage(paths: list[str]) -> float:
    """Share of products with a non-empty category path."""
    if not paths:
        return 0.0
    known = 0
    for path in paths:
        if path:
            known += 1
    return known / len(paths)


def top_categories(paths: list[str], max_categories: int, other: str = "Other") -> list[str]:
    """Keep the most frequent paths; rarer or missing paths become `other`."""
    counts = Counter(paths)
    counts.pop("", None)
    kept: set[str] = set()
    for path, _ in counts.most_common(max_categories):
        kept.add(path)
    names: list[str] = []
    for path in paths:
        names.append(path if path in kept else other)
    return names
