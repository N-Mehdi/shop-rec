"""Measure client-side latency (p50/p95/p99) of every recommendation endpoint."""

import json
import random
import time

import httpx
import numpy as np

from shoprec.config import category_parser, load_settings
from shoprec.tracking import init_run
from shoprec.utils import get_logger

LOGGER = get_logger("benchmark_api")
BLOCKS = ["for-you", "bought-together", "similar", "final"]


def percentiles(values: list[float]) -> dict[str, float]:
    """p50, p95 and p99 in milliseconds."""
    array = np.asarray(values) * 1000
    return {
        "p50_ms": float(np.percentile(array, 50)),
        "p95_ms": float(np.percentile(array, 95)),
        "p99_ms": float(np.percentile(array, 99)),
        "mean_ms": float(array.mean()),
    }


def main() -> None:
    """Query each block for distinct users after a warm-up, then log the percentiles."""
    parser = category_parser(__doc__)
    parser.add_argument("--users", type=int, default=300)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--api-url", default=None)
    args = parser.parse_args()
    settings = load_settings(category=args.category)
    url = args.api_url or settings.api_url
    k = settings.top_k
    client = httpx.Client(base_url=url, timeout=60)
    pool: list[str] = []
    category = {"category": settings.category}
    users_query = {"limit": 500, "min_history": 1, **category}
    for user in client.get("/users", params=users_query).json():
        pool.append(user["user_id"])
    random.Random(settings.seed).shuffle(pool)
    for user_id in pool[: args.warmup]:
        client.get(f"/recommendations/{user_id}/final", params={"k": k, **category})
    users = pool[args.warmup : args.warmup + args.users]
    report: dict[str, dict[str, float]] = {}
    for block in BLOCKS:
        timings: list[float] = []
        for user_id in users:
            started = time.perf_counter()
            response = client.get(
                f"/recommendations/{user_id}/{block}", params={"k": k, **category}
            )
            response.raise_for_status()
            timings.append(time.perf_counter() - started)
        report[block] = percentiles(timings)
        LOGGER.info(
            "%-16s p50=%.1f ms p95=%.1f ms", block, report[block]["p50_ms"], report[block]["p95_ms"]
        )
    path = settings.results_dir / "latency.json"
    body = {"category": settings.category, "users": len(users), "k": k, "blocks": report}
    path.write_text(json.dumps(body, indent=2) + "\n")
    run = init_run(settings, job_type="benchmark", name="api_latency", config={"users": len(users)})
    for block, values in report.items():
        for key, value in values.items():
            run.summary[f"{block}/{key}"] = value
    run.finish()


if __name__ == "__main__":
    main()
