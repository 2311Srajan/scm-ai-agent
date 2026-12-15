import json

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, ToolMessage

from api.main import app
from scm_agent.graph import ask, build_graph, extract_entities
from scm_agent.retriever import search
from scm_agent.tools import find_transfer_options, inventory, list_low_stock


def test_low_stock_is_really_below_reorder_point():
    rows = list_low_stock.invoke({"warehouse": "Chennai"})
    assert rows and all(r["on_hand"] < r["reorder_point"] and r["warehouse"] == "Chennai" for r in rows)
    covers = [r["days_of_cover"] for r in rows]
    assert covers == sorted(covers)


def test_transfer_never_drops_sender_below_its_reorder_point():
    for opt in find_transfer_options.invoke({"sku": "SKU-101", "to_warehouse": "Chennai"}):
        src = next(r for r in inventory() if r["sku"] == "SKU-101" and r["warehouse"] == opt["from_warehouse"])
        assert src["on_hand"] - opt["transferable_units"] >= src["reorder_point"]


def test_entities_from_hinglish_and_product_names():
    assert extract_entities("PO 5040 kab aayega?")["po_id"] == "PO-5040"
    assert extract_entities("gear pump inventory in Pune") == {"sku": "SKU-114", "warehouse": "Pune"}


def test_retrieval_finds_escalation_sop():
    assert search("How do we escalate a delayed PO?")[0]["doc"] == "delayed-po-escalation.md"


def test_two_agents_run_in_parallel_for_mixed_question():
    out = ask("bearing stock in Pune and its open orders")
    assert out["routes"] == ["inventory", "orders"]
    assert {f["agent"] for f in out["findings"]} == {"inventory", "orders"}


class FakeLLM:
    """Scripted chat model: routes to orders, calls get_po_status once, then writes an answer."""

    def __init__(self):
        self.tool_calls_seen = 0

    def with_structured_output(self, schema):
        outer = self

        class Router:
            def invoke(self, _):
                return schema(routes=["orders"])
        return Router()

    def bind_tools(self, tools):
        outer = self

        class Bound:
            def invoke(self, msgs):
                if isinstance(msgs[-1], ToolMessage):
                    return AIMessage(content="done")
                outer.tool_calls_seen += 1
                return AIMessage(content="", tool_calls=[{"name": "get_po_status", "args": {"po_id": "PO-5012"}, "id": "c1"}])
        return Bound()

    def invoke(self, msgs):
        facts = msgs[-1].content
        return AIMessage(content="PO-5012 is Delayed" if "Delayed" in facts else "unknown")


def test_llm_mode_runs_tool_calling_loop():
    llm = FakeLLM()
    out = ask("where is PO-5012", graph=build_graph(llm))
    assert out["routes"] == ["orders"] and llm.tool_calls_seen == 1
    assert out["findings"][0]["tool"] == "get_po_status"
    assert out["answer"] == "PO-5012 is Delayed"


def test_api():
    client = TestClient(app)
    home = client.get("/")
    assert home.status_code == 200 and "supply-chain agents" in home.text
    assert client.get("/health").json()["status"] == "ok"
    r = client.post("/ask", json={"question": "What is the status of PO-5012?"})
    assert r.status_code == 200 and "PO-5012" in r.json()["answer"]
    assert client.post("/ask", json={"question": ""}).status_code == 422


def test_text2sql_answers_aggregate_question():
    from scm_agent.text2sql import answer, run_sql
    res = answer("How many purchase orders are delayed?")
    assert res["rows"] == run_sql("SELECT COUNT(*) FROM purchase_orders WHERE status='Delayed'")["rows"]


def test_sql_guard_blocks_writes():
    import pytest
    from scm_agent.text2sql import UnsafeSQL, run_sql
    for bad in ["DROP TABLE inventory", "SELECT 1; DELETE FROM inventory", "UPDATE inventory SET on_hand = 0"]:
        with pytest.raises(UnsafeSQL):
            run_sql(bad)
    assert run_sql("SELECT COUNT(*) FROM inventory")["rows"] == [[60]]


def test_analytics_agent_in_graph():
    out = ask("Which supplier has the most delayed orders?")
    assert out["routes"] == ["analytics"]
    assert out["findings"][0]["tool"] == "text2sql" and len(out["findings"][0]["result"]["rows"]) == 1


def test_dspy_program_runs_and_metric_checks_execution():
    dspy = __import__("pytest").importorskip("dspy")
    from dspy.utils import DummyLM

    from scm_agent.dspy_text2sql import Text2SQL, execution_match
    gold = "SELECT COUNT(*) FROM purchase_orders WHERE status='Delayed'"
    lm = DummyLM([{"plan": "count delayed rows", "sql": gold},
                  {"plan": "wrong table", "sql": "SELECT COUNT(*) FROM inventory"}])
    dspy.configure(lm=lm)
    ex = dspy.Example(question="How many purchase orders are delayed?", gold_sql=gold).with_inputs("question")
    prog = Text2SQL()
    assert execution_match(ex, prog(question=ex.question)) == 1
    assert execution_match(ex, prog(question=ex.question)) == 0
    assert execution_match(ex, dspy.Prediction(sql="DROP TABLE inventory")) == 0


def test_concurrent_cold_start_does_not_deadlock():
    """Regression: the first parallel requests used to race to build SQLite and FAISS and deadlock."""
    from concurrent.futures import ThreadPoolExecutor

    from scm_agent import retriever, text2sql
    retriever._build_store.cache_clear()
    text2sql._connection.cache_clear()
    qs = ["Which supplier has the most delayed orders?", "How do we escalate a delayed PO?"] * 10
    with ThreadPoolExecutor(max_workers=10) as pool:
        outs = list(pool.map(lambda q: ask(q), qs, timeout=60))
    assert all(o["answer"] for o in outs)
