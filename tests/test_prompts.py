"""The prompt library: released texts are locked, variables are checked, results match their reports."""
import json
import sys
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import eval_llm  # noqa: E402
import eval_prompts  # noqa: E402
from scm_agent import prompts  # noqa: E402
from scm_agent.text2sql import SCHEMA, run_sql  # noqa: E402


def test_released_prompts_are_unchanged():
    for name, p in prompts.registry().items():
        assert p["versions"][p["active"]]["status"] == "active"
        assert {f.stem for f in (prompts.PROMPTS / name).glob("*.txt")} == set(p["versions"])
        for ver, entry in p["versions"].items():
            assert prompts.sha256(name, ver) == entry["sha256"], f"{name}/{ver} was edited: add a new version instead"


def test_every_version_renders(monkeypatch):
    for name, p in prompts.registry().items():
        for ver in p["versions"]:
            monkeypatch.setenv(f"SCM_PROMPT_{name.upper()}", ver)
            out = prompts.render(name, **{v: f"<{v}>" for v in p["variables"]})
            assert all(f"<{v}>" in out for v in p["variables"]) and "$" not in out


def test_wrong_variables_and_versions_are_refused(monkeypatch):
    with pytest.raises(ValueError):
        prompts.render("text2sql", question="q")
    with pytest.raises(ValueError):
        prompts.render("router", question="q")
    monkeypatch.setenv("SCM_PROMPT_TEXT2SQL", "v99")
    with pytest.raises(KeyError):
        prompts.render("text2sql", schema=SCHEMA, question="q")


def test_registry_scores_match_the_reports():
    for p in prompts.registry().values():
        for entry in p["versions"].values():
            for r in entry["results"]:
                s = json.loads((ROOT / r["report"]).read_text(encoding="utf-8"))["summary"]
                key = "routing_exact_match" if r["measure"].startswith("routing") else "correct"
                assert s[key] == r["score"] and s["model"] == r["model"]


def test_readme_table_is_up_to_date():
    assert eval_prompts.table() in (prompts.PROMPTS / "README.md").read_text(encoding="utf-8")


def test_grounding_check_finds_invented_numbers():
    row = {"question": "SKU-113 stock?", "trace": ["supervisor -> inventory", 'inventory: check_stock({"sku": "SKU-113"})'],
           "answer": "1. Pune has 1,082 units of SKU-113."}
    assert eval_prompts.ungrounded(row) == []
    assert eval_prompts.ungrounded({**row, "answer": "Pune has 1,083 units of SKU-999."}) == ["1083", "SKU-999"]


def test_version_comparison_uses_each_prompt_and_set3_is_new(tmp_path):
    gold = {r["question"]: r["gold_sql"] for r in eval_llm.load("text2sql_set3.jsonl")}
    old = {r["question"].lower() for f in ("text2sql_dev", "text2sql_heldout") for r in eval_llm.load(f"{f}.jsonl")}
    assert len(gold) == 15 and not old & {q.lower() for q in gold}
    assert all(run_sql(sql)["rows"] for sql in gold.values())

    class OnlyV2:
        """Right answers for v2, wrong ones for v1: shows the version really reaches the model."""
        def invoke(self, prompt):
            q = prompt.rsplit("\nQ: ", 1)[1].split("\nSQL:")[0]
            return AIMessage(content=gold[q] if "Rules:" in prompt else "SELECT 'x'")

    scores = eval_prompts.compare_text2sql(["v1", "v2"], OnlyV2(), "fake", tmp_path, tmp_path)
    assert scores == {"v1": "0/15", "v2": "15/15"}
    assert prompts.version("text2sql") == "v1"
