import math

import pytest

from shoprec.evaluation.metrics import catalog_coverage, dcg_at_k, ndcg_at_k, recall_at_k


def test_recall_counts_hits_in_top_k_only():
    assert recall_at_k(["a", "b", "c"], {"a", "c"}, k=2) == 0.5
    assert recall_at_k(["a", "b", "c"], {"a", "c"}, k=3) == 1.0
    assert recall_at_k(["x", "y"], {"a"}, k=2) == 0.0


def test_recall_requires_relevant_items():
    with pytest.raises(ValueError):
        recall_at_k(["a"], set(), k=1)


def test_dcg_uses_log2_rank_discount():
    assert dcg_at_k(["x", "a"], {"a"}, k=2) == pytest.approx(1 / math.log2(3))


def test_ndcg_perfect_and_partial():
    assert ndcg_at_k(["a", "b"], {"a", "b"}, k=2) == pytest.approx(1.0)
    assert ndcg_at_k(["x", "a"], {"a"}, k=2) == pytest.approx(1 / math.log2(3))
    # ideal DCG is capped at k hits even with more relevant items
    assert ndcg_at_k(["a"], {"a", "b", "c"}, k=1) == pytest.approx(1.0)
    assert ndcg_at_k(["x"], {"a"}, k=1) == 0.0


def test_coverage_counts_distinct_items_in_top_k():
    lists = [["a", "b", "z"], ["a", "c"]]
    assert catalog_coverage(lists, catalog_size=10, k=2) == pytest.approx(0.3)


def test_coverage_rejects_empty_catalog():
    with pytest.raises(ValueError):
        catalog_coverage([["a"]], catalog_size=0, k=1)
