"""Measure client-side latency (p50/p95/p99) of the customer blocks or of basket sessions.

`--target blocks` (default) queries the four GET blocks for distinct customers and writes
results/<category>/latency.json; `--target session` posts baskets of 1, 3 and 10 products (the
last purchases of distinct customers) to /recommendations/session and writes
session_latency.json (merged per basket size, so that each size can be measured on its own
freshly started API with `--basket-sizes 3`). Run each target against a freshly started API.
"""

import json
import random
import time
from typing import Any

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


def user_pool(client: httpx.Client, category: str, min_history: int, seed: int) -> list[str]:
    """The 500 most active customers with at least `min_history` purchases, shuffled."""
    pool: list[str] = []
    query = {"limit": 500, "min_history": min_history, "category": category}
    for user in client.get("/users", params=query).json():
        pool.append(user["user_id"])
    random.Random(seed).shuffle(pool)
    return pool


def last_purchases(client: httpx.Client, category: str, user_id: str, size: int) -> list[str]:
    """The last `size` purchases of a customer, oldest first (a realistic basket)."""
    rows = client.get(f"/users/{user_id}/history", params={"category": category}).json()["items"]
    basket: list[str] = []
    for row in rows[-size:]:
        basket.append(row["item_id"])
    return basket


def post_basket(client: httpx.Client, category: str, basket: list[str], k: int) -> float:
    """Seconds taken by one /recommendations/session call."""
    body = {"category": category, "items": basket, "k": k}
    started = time.perf_counter()
    client.post("/recommendations/session", json=body).raise_for_status()
    return time.perf_counter() - started


def bench_sessions(client: httpx.Client, settings: Any, args: Any, k: int) -> tuple[dict, int]:
    """Latency of /recommendations/session per basket size, distinct customers for every call."""
    category = settings.category
    sizes: list[int] = []
    for value in args.basket_sizes.split(","):
        sizes.append(int(value))
    pool = user_pool(client, category, max(sizes), settings.seed)
    for user_id in pool[: args.warmup]:
        post_basket(client, category, last_purchases(client, category, user_id, sizes[0]), k)
    per_size = min(args.users, (len(pool) - args.warmup) // len(sizes))
    report: dict[str, dict[str, float]] = {}
    start = args.warmup
    for size in sizes:
        users = pool[start : start + per_size]
        start += per_size
        baskets: list[list[str]] = []
        for user_id in users:
            baskets.append(last_purchases(client, category, user_id, size))
        timings: list[float] = []
        for basket in baskets:
            timings.append(post_basket(client, category, basket, k))
        report[f"basket-{size}"] = percentiles(timings)
        LOGGER.info(
            "basket of %2d     p50=%.1f ms p95=%.1f ms (%d baskets)",
            size,
            report[f"basket-{size}"]["p50_ms"],
            report[f"basket-{size}"]["p95_ms"],
            len(baskets),
        )
    return report, per_size


def save(settings: Any, name: str, report: dict, users: int, k: int, merge: bool = False) -> None:
    """Write the report next to the category's results (merged into it if asked), log to W&B."""
    path = settings.results_dir / f"{name}.json"
    body = {"category": settings.category, "users": users, "k": k, "blocks": {}}
    if merge and path.exists():
        body["blocks"] = json.loads(path.read_text())["blocks"]
    for block, values in report.items():
        body["blocks"][block] = values
    path.write_text(json.dumps(body, indent=2) + "\n")
    run = init_run(settings, job_type="benchmark", name=f"api_{name}", config={"users": users})
    for block, values in report.items():
        for key, value in values.items():
            run.summary[f"{block}/{key}"] = value
    run.finish()


def main() -> None:
    """Query each block (or basket size) for distinct users after a warm-up, log percentiles."""
    parser = category_parser(__doc__)
    parser.add_argument("--target", choices=["blocks", "session"], default="blocks")
    parser.add_argument("--users", type=int, default=300, help="calls per block or basket size")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--basket-sizes", default="1,3,10")
    parser.add_argument("--api-url", default=None)
    args = parser.parse_args()
    settings = load_settings(category=args.category)
    url = args.api_url or settings.api_url
    k = settings.top_k
    client = httpx.Client(base_url=url, timeout=60)
    if args.target == "session":
        report, calls = bench_sessions(client, settings, args, k)
        save(settings, "session_latency", report, calls, k, merge=True)
        return
    category = {"category": settings.category}
    pool = user_pool(client, settings.category, 1, settings.seed)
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
    save(settings, "latency", report, len(users), k)


if __name__ == "__main__":
    main()
