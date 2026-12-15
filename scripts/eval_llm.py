"""Evaluate LLM mode (Gemini) on the held-out sets, with the same ground truth and scoring as offline mode.

  export GOOGLE_API_KEY=...                  (or let run_llm_eval.sh ask for it)
  python scripts/eval_llm.py                 held-out agent questions (30) + held-out Text2SQL (15)
  SCM_GEMINI_MODEL=... SCM_LLM_RPM=...       model and requests per minute (default 8, for the free tier)

Rules that keep the score honest:
  * Prompts are the ones in the repo. Nothing is tuned on these questions.
  * Each question is asked once. Wrong answers are never retried.
  * A network or quota error is not an answer: the run stops, keeps what is done, and continues when started again.
  * If the model fails in any other way on a question, that question counts as wrong.
Writes reports/eval_llm_set2.json and reports/eval_llm_text2sql.json only when a set is complete.
"""
import json
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from eval import check_passes  # noqa: E402
from eval_text2sql import canon  # noqa: E402
from scm_agent.graph import ask, build_graph  # noqa: E402
from scm_agent import prompts  # noqa: E402
from scm_agent.text2sql import answer, run_sql  # noqa: E402
from scm_agent.tracking import log_run  # noqa: E402

MODEL = os.environ.get("SCM_GEMINI_MODEL", "gemini-flash-latest")
API_SIGNS = ("429", "resource_exhausted", "quota", "500 ", "503", "504", "unavailable", "deadline", "timed out",
             "timeout", "connection", "connect", "api key", "api_key", "401", "403", "permission_denied",
             "404", "not_found", "network", "resolve")


class ApiDown(Exception):
    pass


def is_api_error(exc):
    text = f"{type(exc).__name__} {exc}".lower()
    return any(s in text for s in API_SIGNS)


def load(name):
    return [json.loads(line) for line in open(ROOT / "eval" / name, encoding="utf-8") if line.strip()]


def run_set(name, items, score, cache_dir):
    """Score each item once. Finished items are cached so a stopped run can continue."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = cache_dir / f"{name}-{MODEL.replace('/', '_')}.jsonl"
    done = {}
    if cache.exists():
        done = {r["question"]: r for r in map(json.loads, cache.read_text(encoding="utf-8").splitlines())}
    for i, item in enumerate(items, 1):
        q = item["question"]
        if q in done:
            continue
        start = time.perf_counter()
        try:
            row = score(item)
        except Exception as exc:
            if is_api_error(exc):
                raise ApiDown(f"{name}: stopped at question {i}/{len(items)}: {str(exc)[:300]}") from exc
            row = {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:300]}
        done[q] = {"question": q, **row, "seconds": round(time.perf_counter() - start, 2)}
        with cache.open("a", encoding="utf-8") as f:
            f.write(json.dumps(done[q], default=str) + "\n")
        print(f"[{name} {i}/{len(items)}] {'ok  ' if row['ok'] else 'MISS'} {q}", flush=True)
    return [done[item["question"]] for item in items]


def agent_scorer(llm):
    graph = build_graph(llm)

    def score(item):
        out = ask(item["question"], graph=graph)
        checks = [check_passes(c, out["findings"])[0] for c in item["checks"]]
        return {"ok": all(checks), "route_ok": sorted(out["routes"]) == sorted(item["routes"]),
                "expected_routes": item["routes"], "routes": out["routes"], "trace": out["trace"],
                "answer": out["answer"]}
    return score


def sql_scorer(llm):
    def score(item):
        pred = answer(item["question"], llm=llm)
        gold = run_sql(item["gold_sql"])["rows"]
        return {"ok": "rows" in pred and canon(pred["rows"]) == canon(gold), "pred_sql": pred["sql"],
                "gold_sql": item["gold_sql"], "error": pred.get("error")}
    return score


def report(name, rows, offline, reports):
    n, correct = len(rows), sum(r["ok"] for r in rows)
    summary = {"mode": "llm", "model": MODEL, "questions": n, "correct": f"{correct}/{n}", "offline_mode": offline,
               "prompts": prompts.versions_in_use(),
               "seconds_p50_including_rate_limit_waits": round(statistics.median(r["seconds"] for r in rows), 2)}
    if "route_ok" in rows[0] or any("route_ok" in r for r in rows):
        summary["routing_exact_match"] = f"{sum(r.get('route_ok', False) for r in rows)}/{n}"
    reports.mkdir(exist_ok=True)
    path = reports / f"eval_llm_{name}.json"
    path.write_text(json.dumps({"summary": summary, "results": rows}, indent=1, default=str), encoding="utf-8")
    log_run("llm-eval", f"{name}-{MODEL}", {"question_set": name, "model": MODEL}, {"correct": correct / n}, [path])
    return summary


def evaluate(llm, reports=ROOT / "reports", cache_dir=ROOT / "var" / "llm_eval"):
    sets = [("text2sql", load("text2sql_heldout.jsonl"), sql_scorer(llm), "14/15"),
            ("set2", load("questions_set2.jsonl"), agent_scorer(llm), "23/30")]
    return [report(name, run_set(name, items, score, cache_dir), offline, reports)
            for name, items, score, offline in sets]


def main():
    if not os.environ.get("GOOGLE_API_KEY"):
        sys.exit("GOOGLE_API_KEY is not set. Get a key at https://aistudio.google.com, or use: bash run_llm_eval.sh")
    from langchain_core.rate_limiters import InMemoryRateLimiter
    from langchain_google_genai import ChatGoogleGenerativeAI
    rpm = float(os.environ.get("SCM_LLM_RPM", "8"))
    llm = ChatGoogleGenerativeAI(model=MODEL, temperature=0, max_retries=6, timeout=120,
                                 rate_limiter=InMemoryRateLimiter(requests_per_second=rpm / 60, max_bucket_size=1))
    try:
        summaries = evaluate(llm)
    except ApiDown as exc:
        sys.exit(f"\nNOT FINISHED. {exc}\nFinished questions are saved. Run the same command again to continue.")
    print("\n=== RESULT ===")
    for s in summaries:
        print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
