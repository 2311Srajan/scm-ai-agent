"""Compare SOP retrieval: LangChain + FAISS (default) vs LlamaIndex (vector, BM25, hybrid).

Retrieval only, so routing errors do not affect it. Sets 1 and 2 reuse the SOP questions of the agent
evaluation (document label). Set 3 is new: 24 questions labelled with document and section.
Run: pip install -r requirements-llamaindex.txt && python scripts/eval_retrieval.py
"""
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scm_agent import llamaindex_retriever as li  # noqa: E402
from scm_agent import retriever as lc  # noqa: E402

SYSTEMS = {"langchain_faiss": lambda q: lc.search(q, 3),
           **{f"llamaindex_{m}": (lambda q, m=m: li.search(q, 3, m)) for m in li.MODES}}


def agent_set(name):
    rows = [json.loads(l) for l in open(ROOT / "eval" / name, encoding="utf-8")]
    return [{"question": r["question"], "doc": c["doc"]} for r in rows for c in r["checks"] if c["type"] == "sop"]


def main():
    sets = {"set1": agent_set("questions.jsonl"), "set2": agent_set("questions_set2.jsonl"),
            "set3_new": [json.loads(l) for l in open(ROOT / "eval" / "retrieval_set3.jsonl", encoding="utf-8")]}
    report = {"summary": {}, "misses": {}}
    for system, fn in SYSTEMS.items():
        fn("warm up")
        for name, rows in sets.items():
            at1 = at3 = sec1 = sec3 = 0
            ms, misses = [], []
            for r in rows:
                t = time.perf_counter()
                hits = fn(r["question"])
                ms.append((time.perf_counter() - t) * 1000)
                docs = [h["doc"] for h in hits]
                at1 += docs[:1] == [r["doc"]]
                at3 += r["doc"] in docs
                if "section" in r:
                    pairs = [(h["doc"], h["section"]) for h in hits]
                    sec1 += pairs[:1] == [(r["doc"], r["section"])]
                    sec3 += (r["doc"], r["section"]) in pairs
                if r["doc"] not in docs:
                    misses.append({"question": r["question"], "expected": r["doc"], "got": docs})
            n = len(rows)
            s = {"doc_hit_at_1": f"{at1}/{n}", "doc_hit_at_3": f"{at3}/{n}"}
            if "section" in rows[0]:
                s |= {"section_hit_at_1": f"{sec1}/{n}", "section_hit_at_3": f"{sec3}/{n}"}
            s["latency_ms_p50"] = round(statistics.median(ms), 2)
            report["summary"][f"{system}/{name}"] = s
            report["misses"][f"{system}/{name}"] = misses
            print(f"{system:20} {name:9} {s}")
    (ROOT / "reports" / "eval_retrieval.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
