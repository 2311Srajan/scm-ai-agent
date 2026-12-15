"""Compile the DSPy Text2SQL program on the dev set, then score zero-shot vs compiled on the held-out set.

Run:  export GOOGLE_API_KEY=...          (or SCM_DSPY_MODEL=openai/gpt-4o-mini with OPENAI_API_KEY)
      python scripts/dspy_text2sql.py
Writes reports/dspy_text2sql.json and models/dspy_text2sql.json, and logs to MLflow.
"""
import json
import os
import sys
from pathlib import Path

import dspy
from dspy.teleprompt import BootstrapFewShot

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scm_agent.dspy_text2sql import Text2SQL, execution_match  # noqa: E402
from scm_agent.tracking import log_run  # noqa: E402


def load(name):
    return [dspy.Example(question=r["question"], gold_sql=r["gold_sql"]).with_inputs("question")
            for r in map(json.loads, open(ROOT / "eval" / f"{name}.jsonl", encoding="utf-8"))]


def score(program, examples):
    return sum(execution_match(ex, program(question=ex.question)) for ex in examples)


def main(lm=None):
    model = os.environ.get("SCM_DSPY_MODEL", "gemini/gemini-2.5-flash")
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") if model.startswith("gemini/") else None
    dspy.configure(lm=lm or dspy.LM(model, temperature=0, cache=True, **({"api_key": key} if key else {})))
    dev, held = load("text2sql_dev"), load("text2sql_heldout")

    zero_shot = Text2SQL()
    compiled = BootstrapFewShot(metric=execution_match, max_bootstrapped_demos=4, max_labeled_demos=4).compile(
        Text2SQL(), trainset=dev)

    result = {"model": model, "optimizer": "BootstrapFewShot(max_bootstrapped_demos=4, max_labeled_demos=4)",
              "trainset": "text2sql_dev (25)", "heldout_questions": len(held),
              "heldout_zero_shot": f"{score(zero_shot, held)}/{len(held)}",
              "heldout_compiled": f"{score(compiled, held)}/{len(held)}"}
    (ROOT / "models").mkdir(exist_ok=True)
    compiled.save(str(ROOT / "models" / "dspy_text2sql.json"))
    (ROOT / "reports" / "dspy_text2sql.json").write_text(json.dumps(result, indent=1))
    log_run("text2sql-eval", f"dspy-{model.split('/')[-1]}", {"generator": "dspy", "model": model},
            {"heldout_zero_shot": int(result["heldout_zero_shot"].split("/")[0]) / len(held),
             "heldout_compiled": int(result["heldout_compiled"].split("/")[0]) / len(held)},
            [ROOT / "reports" / "dspy_text2sql.json"])
    print(json.dumps(result, indent=1))
    return result


if __name__ == "__main__":
    main()
