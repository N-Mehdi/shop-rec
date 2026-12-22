"""Persist metrics per experiment and render the README result tables (one pair per category)."""

import json
from pathlib import Path
from typing import Any

COLUMNS = [
    ("recall@10", "Recall@10"),
    ("ndcg@10", "nDCG@10"),
    ("coverage@10", "Coverage@10"),
    ("warm_ndcg@10", "Warm-item nDCG@10"),
    ("new_recall@10", "New-item Recall@10"),
    ("new_ndcg@10", "New-item nDCG@10"),
]


def load_results(path: Path) -> dict[str, Any]:
    """Read the results file, empty when it does not exist yet."""
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def save_result(
    path: Path,
    key: str,
    step: int,
    model: str,
    metrics: dict[str, float],
    config: dict[str, Any] | None = None,
) -> None:
    """Insert or replace one experiment (metrics and chosen configuration) in the results file."""
    results = load_results(path)
    results[key] = {"step": step, "model": model, "metrics": metrics, "config": config or {}}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def render_table(results: dict[str, Any]) -> str:
    """Render the results as a Markdown table ordered by step."""
    header = "| Step | Model |"
    separator = "|---:|---|"
    for _, label in COLUMNS:
        header += f" {label} |"
        separator += "---:|"
    lines = [header, separator]
    ordered = sorted(results.values(), key=lambda entry: (entry["step"], entry["model"]))
    for entry in ordered:
        line = f"| {entry['step']} | {entry['model']} |"
        for metric, _ in COLUMNS:
            value = entry["metrics"].get(metric)
            line += " – |" if value is None else f" {value:.4f} |"
        lines.append(line)
    return "\n".join(lines)


def markers(kind: str, category: str) -> tuple[str, str]:
    """Start and end markers of a README block (kind = RESULTS or SUMMARY) of a category."""
    return f"<!-- {kind}:{category}:START -->", f"<!-- {kind}:{category}:END -->"


def replace_block(readme: Path, kind: str, category: str, table: str) -> None:
    """Replace the text between the markers of one block, raising when they are missing."""
    start, end = markers(kind, category)
    text = readme.read_text(encoding="utf-8")
    if start not in text or end not in text:
        raise ValueError(f"README has no {kind} markers for {category}")
    before, rest = text.split(start, 1)
    _, after = rest.split(end, 1)
    readme.write_text(f"{before}{start}\n{table}\n{end}{after}", encoding="utf-8")


def update_readme(readme: Path, results: dict[str, Any], category: str) -> None:
    """Replace the detailed results table of a category."""
    replace_block(readme, "RESULTS", category, render_table(results))


HEADLINES = [
    (1, "popularity_recent", "Popularity baseline (last 180 days)"),
    (2, "cooccurrence", 'Co-occurrence ("Frequently bought together")'),
    (3, "similar_fused", "Similar products (text + CLIP image, Qdrant)"),
    (4, "sasrec", 'SASRec ("Recommended for you")'),
    (5, "reranker", "LightGBM reranker over all sources"),
]


def _cell(value: float | None) -> str:
    """Four-decimal cell or a dash."""
    return "–" if value is None else f"{value:.4f}"


def render_summary(results: dict[str, Any], latency: dict[str, Any], drift: dict[str, Any]) -> str:
    """One row per step: headline model metrics, then serving latency and drift monitoring."""
    lines = [
        "| Step | Component | Recall@10 | nDCG@10 | Coverage@10 | New-item Recall@10 "
        "| Key result |",
        "|---:|---|---:|---:|---:|---:|---|",
    ]
    baseline = results["popularity_recent"]["metrics"]["ndcg@10"]
    previous = baseline
    for step, key, label in HEADLINES:
        if key not in results:
            continue
        metrics = results[key]["metrics"]
        ndcg = metrics["ndcg@10"]
        note = "baseline"
        if step > 1:
            note = (
                f"nDCG {ndcg / baseline - 1:+.0%} vs popularity, "
                f"{ndcg / previous - 1:+.0%} vs best so far"
            )
        previous = max(previous, ndcg)
        lines.append(
            f"| {step} | {label} | {_cell(metrics['recall@10'])} | {_cell(ndcg)} | "
            f"{_cell(metrics['coverage@10'])} | {_cell(metrics['new_recall@10'])} | {note} |"
        )
    if latency:
        blocks = latency["blocks"]
        lines.append(
            "| 6 | FastAPI + Streamlit serving | – | – | – | – | p95 latency: final "
            f"{blocks['final']['p95_ms']:.0f} ms, similar {blocks['similar']['p95_ms']:.0f} ms, "
            f"for-you {blocks['for-you']['p95_ms']:.0f} ms |"
        )
    if drift:
        dims = drift["dimensions"]
        recommended = dims["recommended_category"]
        purchased = dims["purchased_category"]
        lines.append(
            "| 7 | Prometheus + Grafana, drift, Docker Compose | – | – | – | – | PSI recommended "
            f"categories {recommended['psi']:.2f}{_alert(recommended)} vs purchases "
            f"{purchased['psi']:.2f}{_alert(purchased)} |"
        )
    return "\n".join(lines)


def _alert(values: dict[str, Any]) -> str:
    """Suffix flagging a drift alert."""
    return " (alert)" if values.get("alert") else ""


def update_summary(readme: Path, table: str, category: str) -> None:
    """Replace the summary table of a category."""
    replace_block(readme, "SUMMARY", category, table)
