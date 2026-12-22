import pytest

from shoprec.monitoring.drift import category_drift, distribution, js_distance, psi, score_drift


def test_identical_distributions_have_no_drift():
    values = ["a", "b", "b", "c"]
    report = category_drift(values, values)
    assert report["psi"] == pytest.approx(0.0)
    assert report["js"] == pytest.approx(0.0)


def test_shifted_distribution_is_flagged():
    reference = ["a"] * 80 + ["b"] * 20
    current = ["a"] * 20 + ["b"] * 80
    assert psi(distribution(reference), distribution(current)) > 0.2
    assert 0 < js_distance(distribution(reference), distribution(current)) <= 1


def test_score_drift_detects_a_mean_shift():
    reference = []
    shifted = []
    for index in range(200):
        reference.append(index / 200)
        shifted.append(index / 200 + 0.5)
    stable = score_drift(reference, reference, bins=10)
    moved = score_drift(reference, shifted, bins=10)
    assert stable["psi"] == pytest.approx(0.0) and stable["ks"] == 0.0
    assert moved["psi"] > 0.2 and moved["ks"] == pytest.approx(0.5, abs=0.01)


def test_metadata_categories_keep_the_most_frequent_paths():
    from shoprec.features.categories import coverage, metadata_paths, top_categories

    paths = metadata_paths(
        [
            ["Video Games", "PC", "Games"],
            ["Video Games", "PC", "Games", "Strategy"],
            ["Video Games", "Xbox One", "Games"],
            [],
            None,
        ],
        start=1,
        depth=2,
    )
    assert paths == ["PC / Games", "PC / Games", "Xbox One / Games", "", ""]
    assert coverage(paths) == 0.6
    assert top_categories(paths, 1) == ["PC / Games", "PC / Games", "Other", "Other", "Other"]
