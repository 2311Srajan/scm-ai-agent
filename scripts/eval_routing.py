"""Precision, recall and F1 of the supervisor's routing, from the saved evaluation reports.

A question can need more than one agent, so this is a multi-label problem. For each agent:
precision = of the times it was called, how often it was needed; recall = of the times it was
needed, how often it was called. Micro pools all agents. Macro is the plain average of the F1s of
the agents that at least one question needs. No question in these sets needs the analytics agent, so
it has no recall or F1 here; calling it still counts against micro precision.

It reads reports/ and runs no model, so it costs nothing and gives the same numbers every time.
Usage: python scripts/eval_routing.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AGENTS = ("inventory", "orders", "analytics", "policy")
REPORTS = {"offline_set1": "eval_results.json", "offline_set2_heldout": "eval_results_set2.json",
           "gemini_set2_heldout": "eval_llm_set2.json"}


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 3), "recall": round(r, 3), "f1": round(f1, 3), "tp": tp, "fp": fp, "fn": fn}


def routing_scores(rows):
    per_agent, totals = {}, [0, 0, 0]
    for a in AGENTS:
        tp = sum(a in r["routes"] and a in r["expected_routes"] for r in rows)
        fp = sum(a in r["routes"] and a not in r["expected_routes"] for r in rows)
        fn = sum(a not in r["routes"] and a in r["expected_routes"] for r in rows)
        per_agent[a] = prf(tp, fp, fn)
        totals = [x + y for x, y in zip(totals, (tp, fp, fn))]
    needed = [v["f1"] for v in per_agent.values() if v["tp"] + v["fn"]]
    for v in per_agent.values():
        if not v["tp"] + v["fn"]:
            v["recall"] = v["f1"] = None
    return {"questions": len(rows), "micro": prf(*totals),
            "macro_f1": round(sum(needed) / len(needed), 3), "per_agent": per_agent}


def main():
    out = {}
    for name, file in REPORTS.items():
        rows = json.loads((ROOT / "reports" / file).read_text(encoding="utf-8"))["results"]
        out[name] = routing_scores(rows)
        m = out[name]["micro"]
        print(f"{name}: precision {m['precision']:.3f}  recall {m['recall']:.3f}  F1 {m['f1']:.3f}  "
              f"macro F1 {out[name]['macro_f1']:.3f}  ({out[name]['questions']} questions)")
        for a, v in out[name]["per_agent"].items():
            scores = "never needed in this set" if v["f1"] is None else (
                f"P {v['precision']:.3f}  R {v['recall']:.3f}  F1 {v['f1']:.3f}")
            print(f"    {a:<10} {scores}  (tp {v['tp']}, fp {v['fp']}, fn {v['fn']})")
    (ROOT / "reports" / "eval_routing.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
