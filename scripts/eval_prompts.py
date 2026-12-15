"""Compare prompt versions, and write the results table in prompts/README.md.

  python scripts/eval_prompts.py --grounding          composer: check the saved Gemini answers (no API key)
  python scripts/eval_prompts.py --text2sql v1 v2     run each version on eval/text2sql_set3.jsonl (GOOGLE_API_KEY)
  python scripts/eval_prompts.py --table              rebuild the table from registry.json and reports/

Why set 3: text2sql v2 was written after reading v1's misses on text2sql_heldout, so that set is no
longer a fair test for it. Both versions are asked the same new questions, once each, same model.
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from scm_agent import prompts, text2sql  # noqa: E402
from scm_agent.graph import TOOLSETS  # noqa: E402

REPORTS = ROOT / "reports"
GROUNDING = "prompt_eval_composer_v1.json"
START, END = "<!-- results:start -->", "<!-- results:end -->"
# SKU and PO codes first, then dates, then plain numbers (also "1,082" and "12.5")
TOKEN = re.compile(r"\b(?:SKU|PO)-\d+\b|\b\d{4}-\d{2}-\d{2}\b|(?<![\w.])\d+(?:,\d{3})*(?:\.\d+)?(?![\w])")


def tokens(text):
    out = set()
    for t in TOKEN.findall(text):
        t = t.replace(",", "")
        out.add(t if "-" in t else f"{float(t):g}")
    return out


def replay(trace):
    """Re-run the tool calls in a saved trace. The tools are deterministic, so this gives back what Gemini saw."""
    by_name = {t.name: t for tools in TOOLSETS.values() for t in tools}
    results = []
    for line in trace[1:]:
        if line.startswith("analytics: text2sql -> "):
            results.append(text2sql.run_sql(line.split(" -> ", 1)[1]))
        else:
            name, args = re.match(r"\w+: (\w+)\((.*)\)$", line, re.S).groups()
            results.append(by_name[name].invoke(json.loads(args)))
    return results


def ungrounded(row):
    """Codes, dates and numbers in the answer that are in neither the question nor the tool results."""
    facts = json.dumps(replay(row["trace"]), default=str)
    answer = re.sub(r"(?m)^\s*\d+\.\s", "", row["answer"])  # "1. " list numbering is not a fact
    return sorted(tokens(answer) - tokens(facts) - tokens(row["question"]))


def grounding():
    source = json.loads((REPORTS / "eval_llm_set2.json").read_text(encoding="utf-8"))
    rows = [{"question": r["question"], "not_in_tool_results": ungrounded(r)} for r in source["results"]]
    ok = sum(not r["not_in_tool_results"] for r in rows)
    out = {"summary": {"prompt": "composer", "version": "v1", "model": source["summary"]["model"],
                       "source": "answers saved in reports/eval_llm_set2.json",
                       "answers": len(rows), "every_number_in_tool_results": f"{ok}/{len(rows)}"}, "results": rows}
    (REPORTS / GROUNDING).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out["summary"], indent=1))
    for r in rows:
        if r["not_in_tool_results"]:
            print("CHECK:", r["question"], r["not_in_tool_results"])


def compare_text2sql(versions, llm, model, reports=REPORTS, cache=ROOT / "var" / "prompt_eval"):
    import eval_llm
    items = eval_llm.load("text2sql_set3.jsonl")
    before, scores = os.environ.get("SCM_PROMPT_TEXT2SQL"), {}
    try:
        for ver in versions:
            os.environ["SCM_PROMPT_TEXT2SQL"] = ver
            # the hash is in the cache name, so answers to a different text are never reused
            name = f"set3-{prompts.version('text2sql')}-{prompts.sha256('text2sql', ver)[:8]}-{model.replace('/', '_')}"
            rows = eval_llm.run_set(name, items, eval_llm.sql_scorer(llm), cache)
            scores[ver] = f"{sum(r['ok'] for r in rows)}/{len(rows)}"
            out = {"summary": {"prompt": "text2sql", "version": ver, "sha256": prompts.sha256("text2sql", ver),
                               "model": model, "question_set": "text2sql_set3", "correct": scores[ver]}, "results": rows}
            path = reports / f"prompt_eval_text2sql_{ver}.json"
            path.write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    finally:
        os.environ.pop("SCM_PROMPT_TEXT2SQL", None)
        if before is not None:
            os.environ["SCM_PROMPT_TEXT2SQL"] = before
    return scores


def results_for(name, ver, entry):
    rows = list(entry["results"])
    if name == "composer" and (REPORTS / GROUNDING).exists():
        s = json.loads((REPORTS / GROUNDING).read_text(encoding="utf-8"))["summary"]
        if s["version"] == ver:
            rows.append({"measure": "answers with every number in the tool results", "model": s["model"],
                         "score": s["every_number_in_tool_results"], "question_set": "questions_set2 (held out)",
                         "report": f"reports/{GROUNDING}"})
    path = REPORTS / f"prompt_eval_{name}_{ver}.json"
    if name == "text2sql" and path.exists():
        s = json.loads(path.read_text(encoding="utf-8"))["summary"]
        rows.append({"measure": "execution accuracy", "score": s["correct"], "model": s["model"],
                     "question_set": s["question_set"], "report": f"reports/{path.name}"})
    return rows


def table():
    lines = ["| Prompt | Version | Status | Question set | Model | Measure | Score |", "|---|---|---|---|---|---|---|"]
    for name, prompt in prompts.registry().items():
        for ver, entry in prompt["versions"].items():
            head = f"| [{name}]({name}/{ver}.txt) | {ver} | {entry['status']} |"
            rows = results_for(name, ver, entry)
            lines += [f"{head} {r['question_set']} | {r['model']} | {r['measure']} | [{r['score']}](../{r['report']}) |"
                      for r in rows] or [f"{head} - | - | - | not scored |"]
    return "\n".join(lines)


def write_table():
    path = ROOT / "prompts" / "README.md"
    doc = path.read_text(encoding="utf-8")
    head, rest = doc.split(START)
    path.write_text(f"{head}{START}\n{table()}\n{END}{rest.split(END)[1]}", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grounding", action="store_true")
    ap.add_argument("--text2sql", nargs="+", metavar="VERSION")
    ap.add_argument("--table", action="store_true")
    args = ap.parse_args()
    if not (args.grounding or args.text2sql or args.table):
        ap.error("choose --grounding, --text2sql or --table")
    if args.grounding:
        grounding()
    if args.text2sql:
        if not os.environ.get("GOOGLE_API_KEY"):
            sys.exit("GOOGLE_API_KEY is not set. Get a key at https://aistudio.google.com")
        import eval_llm
        from langchain_core.rate_limiters import InMemoryRateLimiter
        from langchain_google_genai import ChatGoogleGenerativeAI
        model = os.environ.get("SCM_GEMINI_MODEL", "gemini-3.5-flash-lite")  # the model v1 was first scored with
        rpm = float(os.environ.get("SCM_LLM_RPM", "8"))
        llm = ChatGoogleGenerativeAI(model=model, temperature=0, max_retries=6, timeout=120,
                                     rate_limiter=InMemoryRateLimiter(requests_per_second=rpm / 60, max_bucket_size=1))
        try:
            print(json.dumps(compare_text2sql(args.text2sql, llm, model), indent=1))
        except eval_llm.ApiDown as exc:
            sys.exit(f"\nNOT FINISHED. {exc}\nFinished questions are saved. Run the same command again to continue.")
    write_table()
    print("prompts/README.md table updated")


if __name__ == "__main__":
    main()
