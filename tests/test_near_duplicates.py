"""Near-duplicate filter of the shopping mode and the validation rule that picks its threshold."""

import numpy as np

from shoprec.models.embeddings import normalize
from shoprec.models.near_duplicates import NO_FILTER, NearDuplicateFilter, choose_threshold
from shoprec.serving.service import near_duplicate_filter

IDS = ["basket", "twin", "twin_other_cat", "cousin", "far", "other_twin", "pop1", "pop2"]
CATEGORIES = {
    "basket": "Games",
    "twin": "Games",
    "twin_other_cat": "Consoles",
    "cousin": "Games",
    "far": "Games",
    "other_twin": "Other",
    "pop1": "Games",
    "pop2": "Consoles",
}


def make_filter(threshold=0.9, categories=None):
    base = np.array([1.0, 0.0, 0.0])
    vectors = []
    for item_id in IDS:
        if item_id in ("basket", "twin", "twin_other_cat", "other_twin"):
            vectors.append(base + np.array([0.0, 0.05, 0.0]) * (item_id != "basket"))
        elif item_id == "cousin":
            vectors.append(np.array([1.0, 0.6, 0.0]))  # cosine ~0.86 with the basket item
        else:
            vectors.append(np.array([0.0, 0.0, 1.0]))  # orthogonal
    row = {}
    for position, item_id in enumerate(IDS):
        row[item_id] = position
    if categories is None:
        categories = CATEGORIES
    return NearDuplicateFilter(normalize(np.array(vectors)), row, categories, threshold, ["Other"])


def test_same_category_and_too_similar_is_dropped():
    near = make_filter(0.9)
    ranked = ["twin", "twin_other_cat", "cousin", "other_twin", "far"]
    assert near.select(["basket"], ranked, [], 10) == [
        "twin_other_cat",
        "cousin",
        "other_twin",
        "far",
    ]


def test_threshold_controls_how_close_counts_as_duplicate():
    ranked = ["twin", "cousin", "far"]
    assert make_filter(0.8).select(["basket"], ranked, [], 10) == ["far"]
    assert make_filter(0.95).select(["basket"], ranked, [], 10) == ["cousin", "far"]
    assert make_filter(0.8).with_threshold(0.95).select(["basket"], ranked, [], 10) == [
        "cousin",
        "far",
    ]


def test_filtered_lists_are_completed_by_the_fallback_without_basket_items():
    near = make_filter(0.9)
    selected = near.select(["basket"], ["twin", "far"], ["basket", "twin", "pop1", "pop2"], 3)
    assert selected == ["far", "pop1", "pop2"]


def test_unknown_or_uncategorised_items_are_never_filtered():
    near = make_filter(0.5, categories={"basket": "Games"})
    assert near.select(["basket"], ["twin", "cousin"], [], 5) == ["twin", "cousin"]
    assert near.select([], ["twin"], [], 5) == ["twin"]  # empty basket: nothing to compare


def test_service_filter_is_disabled_above_one_or_without_categories():
    near = make_filter()

    class Index:
        vectors = near.vectors
        row = near.row

    shopping = {"near_duplicate_threshold": 1.5, "ignored_categories": ["Other"]}
    assert near_duplicate_filter(shopping, Index, CATEGORIES) is None
    shopping["near_duplicate_threshold"] = 0.9
    assert near_duplicate_filter(shopping, Index, {}) is None
    assert near_duplicate_filter(shopping, Index, CATEGORIES).threshold == 0.9


def rows_for(values):
    rows = []
    for block, threshold, ndcg in values:
        rows.append({"block": block, "threshold": threshold, "ndcg@10": ndcg})
    return rows


def test_threshold_is_the_lowest_within_tolerance_on_validation():
    shopping = {
        "threshold_grid": [0.7, 0.8, 0.9],
        "max_relative_ndcg_loss": 0.02,
        "selection_blocks": ["a", "b"],
    }
    rows = rows_for(
        [
            ("a", NO_FILTER, 0.10),
            ("b", NO_FILTER, 0.20),
            ("a", 0.7, 0.090),  # -10%
            ("b", 0.7, 0.190),
            ("a", 0.8, 0.099),  # mean ratio 0.9925: within 2%
            ("b", 0.8, 0.199),
            ("a", 0.9, 0.100),
            ("b", 0.9, 0.200),
        ]
    )
    assert choose_threshold(rows, shopping, 10) == 0.8
    shopping["max_relative_ndcg_loss"] = 0.0
    assert choose_threshold(rows, shopping, 10) == 0.9
    worse = rows_for(
        [("a", NO_FILTER, 0.1), ("b", NO_FILTER, 0.2), ("a", 0.9, 0.05), ("b", 0.9, 0.1)]
    )
    shopping["threshold_grid"] = [0.9]
    assert choose_threshold(worse, shopping, 10) == 0.9  # nothing fits: the mildest filter
