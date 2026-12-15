"""Execution accuracy of Text2SQL: run the generated SQL and the gold SQL, compare the results.

Rows are compared as sorted lists with numbers rounded to 2 decimals; column names are ignored.
Run: python scripts/eval_text2sql.py              (dev set)
     python scripts/eval_text2sql.py --heldout    (held-out set)
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scm_agent.text2sql import answer, run_sql  # noqa: E402
from scm_agent.tracking import log_run  # noqa: E402


def canon(rows):
    return sorted(tuple(round(v, 2) if isinstance(v, float) else v for v in r) for r in rows)


def main():
    held = "--heldout" in sys.argv
    name = "text2sql_heldout" if held else "text2sql_dev"
    items = [json.loads(l) for l in open(ROOT / "eval" / f"{name}.jsonl", encoding="utf-8")]
    results, times = [], []
    for it in items:
        gold = run_sql(it["gold_sql"])["rows"]
        t = time.perf_counter()
        pred = answer(it["question"])
        times.append((time.perf_counter() - t) * 1000)
        ok = "rows" in pred and canon(pred["rows"]) == canon(gold)
        results.append({"question": it["question"], "ok": ok, "pred_sql": pred["sql"], "gold_sql": it["gold_sql"],
                        "error": pred.get("error")})
    n, correct = len(results), sum(r["ok"] for r in results)
    times.sort()
    summary = {"set": name, "questions": n, "execution_accuracy": f"{correct}/{n} ({100 * correct / n:.1f}%)",
               "sql_errors": sum(bool(r["error"]) for r in results),
               "latency_ms_p50": round(times[n // 2], 2), "latency_ms_p95": round(times[int(0.95 * (n - 1))], 2)}
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / f"eval_{name}.json").write_text(json.dumps({"summary": summary, "results": results}, indent=1))
    for k, v in summary.items():
        print(f"{k:20} {v}")
    log_run("text2sql-eval", f"{name}-offline", {"question_set": name, "generator": "offline"},
            {"execution_accuracy": correct / n, "sql_errors": summary["sql_errors"],
             "latency_ms_p95": summary["latency_ms_p95"]}, [ROOT / "reports" / f"eval_{name}.json"])
    for r in results:
        if not r["ok"]:
            print(f"FAIL: {r['question']}\n  pred: {r['pred_sql']}\n  gold: {r['gold_sql']}" + (f"\n  error: {r['error']}" if r["error"] else ""))


if __name__ == "__main__":
    main()
