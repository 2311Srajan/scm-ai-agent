"""Evaluate the multi-agent workflow on eval/questions.jsonl (offline mode).

Ground truth is recomputed here with pandas, separately from the agent's tools, and compared with
what the agents' tool calls returned. Writes reports/eval_results.json.

Run: python scripts/eval.py            (set 1, eval/questions.jsonl)
     python scripts/eval.py --set 2    (set 2, eval/questions_set2.jsonl)
"""
import json
import statistics
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scm_agent.graph import ask, build_graph  # noqa: E402
from scm_agent import ml_router  # noqa: E402
from scm_agent.tracking import log_run, ratio  # noqa: E402

INV = pd.read_csv(ROOT / "data" / "inventory.csv")
PO = pd.read_csv(ROOT / "data" / "purchase_orders.csv").fillna("")
TODAY = pd.Timestamp("2026-12-15")


def _filter(df, **kw):
    for col, val in kw.items():
        if val:
            df = df[df[col] == val]
    return df


def truth(c):
    t = c["type"]
    if t == "low_stock":
        d = _filter(INV[INV.on_hand < INV.reorder_point], warehouse=c.get("warehouse"), category=c.get("category"))
        return "list_low_stock", set(d.sku + "@" + d.warehouse)
    if t == "stock":
        d = _filter(INV[INV.sku == c["sku"]], warehouse=c.get("warehouse"))
        return "check_stock", set(d.sku + "@" + d.warehouse + "=" + d.on_hand.astype(str))
    if t == "transfer":
        d = INV[(INV.sku == c["sku"]) & (INV.warehouse != c["to"]) & (INV.on_hand > INV.reorder_point)]
        return "find_transfer_options", set(d.warehouse)
    if t == "po":
        d = PO[PO.po_id == c["po_id"]]
        return "get_po_status", set(d.po_id + ":" + d.status + ":" + d.eta)
    if t == "delayed":
        d = _filter(PO[PO.status == "Delayed"], supplier=c.get("supplier"), warehouse=c.get("warehouse"))
        return "list_delayed_orders", set(d.po_id)
    if t == "open":
        d = _filter(PO[(PO.sku == c["sku"]) & (PO.status != "Delivered")], warehouse=c.get("warehouse"))
        return "open_orders_for_sku", set(d.po_id)
    if t == "sop":
        return "search_sop", c["doc"]
    raise ValueError(t)


def observed(tool, result):
    if tool == "list_low_stock":
        return {f"{r['sku']}@{r['warehouse']}" for r in result}
    if tool == "check_stock":
        return {f"{r['sku']}@{r['warehouse']}={r['on_hand']}" for r in result}
    if tool == "find_transfer_options":
        return {r["from_warehouse"] for r in result}
    if tool == "get_po_status":
        return {f"{r['po_id']}:{r['status']}:{r['eta'] or ''}" for r in result}
    if tool in ("list_delayed_orders", "open_orders_for_sku"):
        return {r["po_id"] for r in result}
    raise ValueError(tool)


def check_passes(c, findings):
    tool, expected = truth(c)
    for f in findings:
        if f["tool"] != tool:
            continue
        if tool == "search_sop":
            docs = [h["doc"] for h in f["result"]]
            return expected in docs, expected == docs[0]
        if observed(tool, f["result"]) == expected:
            return True, None
    return False, None


def main():
    set2 = "--set" in sys.argv and sys.argv[sys.argv.index("--set") + 1] == "2"
    qfile, rfile = ("questions_set2.jsonl", "eval_results_set2.json") if set2 else ("questions.jsonl", "eval_results.json")
    if ml_router.model_path():  # keep the fine-tuned router's results separate from the baseline
        rfile = rfile.replace(".json", "_distilbert.json")
    rows = [json.loads(l) for l in open(ROOT / "eval" / qfile, encoding="utf-8")]
    graph = build_graph()
    ask("warm-up", graph=graph)
    results, latencies = [], []
    for r in rows:
        out = ask(r["question"], graph=graph)
        latencies.append(out["latency_ms"])
        route_ok = sorted(out["routes"]) == sorted(r["routes"])
        checks = [check_passes(c, out["findings"]) for c in r["checks"]]
        results.append({"question": r["question"], "expected_routes": r["routes"], "routes": out["routes"],
                        "route_ok": route_ok, "answer_ok": all(ok for ok, _ in checks),
                        "checks": [{"check": c, "ok": ok, "sop_top1": top1} for c, (ok, top1) in zip(r["checks"], checks)],
                        "trace": out["trace"]})

    n = len(results)
    sop = [c for r in results for c in r["checks"] if c["check"]["type"] == "sop"]
    data_checks = [c for r in results for c in r["checks"] if c["check"]["type"] != "sop"]
    multi = [r for r in results if len(r["expected_routes"]) > 1]
    latencies.sort()
    summary = {
        "questions": n,
        "routing_exact_match": f"{sum(r['route_ok'] for r in results)}/{n}",
        "fully_correct_answers": f"{sum(r['answer_ok'] for r in results)}/{n}",
        "data_tool_checks_correct": f"{sum(c['ok'] for c in data_checks)}/{len(data_checks)}",
        "sop_retrieval_hit_at_3": f"{sum(c['ok'] for c in sop)}/{len(sop)}",
        "sop_retrieval_hit_at_1": f"{sum(bool(c['sop_top1']) for c in sop)}/{len(sop)}",
        "multi_agent_questions_correct": f"{sum(r['answer_ok'] for r in multi)}/{len(multi)}",
        "latency_ms_p50": round(statistics.median(latencies), 2),
        "latency_ms_p95": round(latencies[int(0.95 * (n - 1))], 2),
    }
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / rfile).write_text(json.dumps({"summary": summary, "results": results}, indent=1))
    for k, v in summary.items():
        print(f"{k:32} {v}")
    router = "distilbert" if ml_router.model_path() else "keyword"
    log_run("agent-eval", f"{qfile.split('.')[0]}-{router}", {"question_set": qfile, "router": router},
            {"routing_exact_match": ratio(summary["routing_exact_match"]),
             "fully_correct": ratio(summary["fully_correct_answers"]),
             "sop_hit_at_3": ratio(summary["sop_retrieval_hit_at_3"]), "latency_ms_p95": summary["latency_ms_p95"]},
            [ROOT / "reports" / rfile])
    for r in results:
        if not (r["route_ok"] and r["answer_ok"]):
            print("FAIL:", r["question"], "| expected", r["expected_routes"], "got", r["routes"], "|", r["trace"])


if __name__ == "__main__":
    main()
