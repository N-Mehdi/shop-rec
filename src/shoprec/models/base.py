"""Shared helpers for recommenders."""

from collections.abc import Iterable


def top_k_excluding(ranked: Iterable[str], exclude: set[str], k: int) -> list[str]:
    """Take the first k items of a ranking that are not in `exclude`."""
    selected: list[str] = []
    for item in ranked:
        if item in exclude:
            continue
        selected.append(item)
        if len(selected) == k:
            break
    return selected


def fill_with(primary: list[str], fallback: Iterable[str], exclude: set[str], k: int) -> list[str]:
    """Complete a short list with fallback items, skipping duplicates and excluded items."""
    selected = list(primary[:k])
    seen = set(selected) | exclude
    for item in fallback:
        if len(selected) >= k:
            break
        if item in seen:
            continue
        selected.append(item)
        seen.add(item)
    return selected
