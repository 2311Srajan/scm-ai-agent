"""Small HTTP load test for the deployed API (POST /ask).

Run: python scripts/load_test.py http://<host>:8000 --requests 500 --concurrency 20
Writes reports/load_test.json: throughput, p50/p95/p99 latency, error rate.
"""
import argparse
import asyncio
import json
import statistics
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
QUESTIONS = ["Which SKUs in Chennai are below reorder point?", "What is the status of PO-5012?",
             "Which supplier has the most delayed orders?", "How do we escalate a delayed PO?",
             "Can we transfer SKU-101 to Chennai?", "Percentage of orders delayed per supplier"]


async def run(base, total, concurrency):
    lat, errors, sem = [], 0, asyncio.Semaphore(concurrency)
    async with httpx.AsyncClient(base_url=base, timeout=30) as client:
        async def one(i):
            nonlocal errors
            async with sem:
                t = time.perf_counter()
                try:
                    r = await client.post("/ask", json={"question": QUESTIONS[i % len(QUESTIONS)]})
                    ok = r.status_code == 200
                except httpx.HTTPError:
                    ok = False
                lat.append((time.perf_counter() - t) * 1000)
                errors += not ok
        start = time.perf_counter()
        await asyncio.gather(*(one(i) for i in range(total)))
        wall = time.perf_counter() - start
    lat.sort()
    pct = lambda p: round(lat[min(len(lat) - 1, int(p * len(lat)))], 1)  # noqa: E731
    return {"target": base, "requests": total, "concurrency": concurrency, "seconds": round(wall, 2),
            "req_per_s": round(total / wall, 1), "p50_ms": pct(0.50), "p95_ms": pct(0.95), "p99_ms": pct(0.99),
            "mean_ms": round(statistics.mean(lat), 1), "error_rate_pct": round(100 * errors / total, 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("--requests", type=int, default=500)
    ap.add_argument("--concurrency", type=int, default=20)
    ap.add_argument("--out", default=str(ROOT / "reports" / "load_test.json"))
    a = ap.parse_args()
    result = asyncio.run(run(a.base.rstrip("/"), a.requests, a.concurrency))
    Path(a.out).write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
