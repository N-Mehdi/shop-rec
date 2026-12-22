import pytest

from shoprec.results import load_results, markers, render_table, save_result, update_readme


def test_render_and_update_readme_only_touches_its_category(tmp_path):
    results_path = tmp_path / "Video_Games" / "metrics.json"
    save_result(results_path, "pop", 1, "Popularity", {"recall@10": 0.01, "ndcg@10": 0.005})
    readme = tmp_path / "README.md"
    games_start, games_end = markers("RESULTS", "Video_Games")
    toys_start, toys_end = markers("RESULTS", "Toys_and_Games")
    readme.write_text(
        f"intro\n{games_start}\nold\n{games_end}\n{toys_start}\ntoys\n{toys_end}\noutro\n"
    )
    update_readme(readme, load_results(results_path), "Video_Games")
    text = readme.read_text()
    assert "| 1 | Popularity | 0.0100 | 0.0050 |" in text
    assert "old" not in text and "toys" in text and text.endswith("outro\n")


def test_render_table_marks_missing_metrics():
    table = render_table({"a": {"step": 2, "model": "M", "metrics": {}}})
    assert "| 2 | M | – |" in table


def test_update_requires_markers(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text("no markers")
    with pytest.raises(ValueError):
        update_readme(readme, {}, "Video_Games")


def test_summary_has_one_row_per_step():
    from shoprec.results import render_summary

    results = {}
    for step, key, value in [
        (1, "popularity_recent", 0.01),
        (3, "similar_fused", 0.02),
        (5, "reranker", 0.03),
    ]:
        results[key] = {
            "step": step,
            "model": key,
            "metrics": {
                "recall@10": value,
                "ndcg@10": value,
                "coverage@10": 0.1,
                "new_recall@10": 0.0,
            },
        }
    latency = {
        "blocks": {
            "final": {"p95_ms": 38.0},
            "similar": {"p95_ms": 52.0},
            "for-you": {"p95_ms": 25.0},
        }
    }
    drift = {
        "dimensions": {
            "recommended_category": {"psi": 1.03, "alert": True},
            "purchased_category": {"psi": 0.04, "alert": False},
        }
    }
    table = render_summary(results, latency, drift)
    rows = table.splitlines()[2:]
    assert len(rows) == 5
    assert "+200% vs popularity, +50% vs best so far" in rows[2]
    assert "p95 latency: final 38 ms" in rows[3]
    assert "categories 1.03 (alert) vs purchases 0.04 |" in rows[4]
