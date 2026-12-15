"""The LLM evaluation is tested with scripted models, so no API key is needed."""
import json
import sys
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import eval_llm  # noqa: E402
from scm_agent.text2sql import llm_sql  # noqa: E402

GOLD = {r["question"]: r["gold_sql"] for r in eval_llm.load("text2sql_heldout.jsonl")}


class GoldSQL:
    """Returns the gold query as a list of parts, the way newer Gemini models reply."""
    def __init__(self, fail_after=None):
        self.calls, self.fail_after = 0, fail_after

    def invoke(self, prompt):
        self.calls += 1
        if self.fail_after is not None and self.calls > self.fail_after:
            raise RuntimeError("429 RESOURCE_EXHAUSTED")
        q = prompt.rsplit("\nQ: ", 1)[1].split("\nSQL:")[0]
        return AIMessage(content=[{"type": "text", "text": f"```sql\n{GOLD[q]}\n```"}])


def test_list_content_is_read_as_text():
    q = next(iter(GOLD))
    assert llm_sql(GoldSQL(), q) == GOLD[q]


def test_quota_error_stops_then_resumes(tmp_path):
    items = eval_llm.load("text2sql_heldout.jsonl")
    with pytest.raises(eval_llm.ApiDown):
        eval_llm.run_set("t", items, eval_llm.sql_scorer(GoldSQL(fail_after=5)), tmp_path)
    second = GoldSQL()
    rows = eval_llm.run_set("t", items, eval_llm.sql_scorer(second), tmp_path)
    assert second.calls == 10 and len(rows) == 15 and all(r["ok"] for r in rows)


def test_wrong_sql_and_model_errors_count_as_wrong(tmp_path):
    class Bad:
        def invoke(self, _):
            return AIMessage(content="SELECT 1 WHERE 1=0")
    items = eval_llm.load("text2sql_heldout.jsonl")[:3]
    assert not any(r["ok"] for r in eval_llm.run_set("a", items, eval_llm.sql_scorer(Bad()), tmp_path))

    def broken(_):
        raise ValueError("bad structured output")
    assert not any(r["ok"] for r in eval_llm.run_set("b", items, broken, tmp_path))


def test_agent_scoring_matches_offline_baseline(tmp_path):
    """With no LLM the scorer must reproduce the published offline result."""
    rows = eval_llm.run_set("s", eval_llm.load("questions_set2.jsonl"), eval_llm.agent_scorer(None), tmp_path)
    assert f"{sum(r['ok'] for r in rows)}/30" == "23/30"
    summary = eval_llm.report("s", rows, "23/30", tmp_path)
    assert summary["routing_exact_match"] == "22/30"
    assert json.loads((tmp_path / "eval_llm_s.json").read_text())["summary"]["correct"] == "23/30"
