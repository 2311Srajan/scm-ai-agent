r"""Multi-agent workflow in LangGraph.

    question -> supervisor --(Send, in parallel)--> inventory_agent ------\
                          \--------------------> orders_agent ----------+
                           \-------------------> analytics_agent (SQL) -+--> composer -> answer
                            \------------------> policy_agent (RAG) ----/

Two modes:
  * offline (default): the supervisor routes by keywords and each agent picks its tool with a
    rule-based planner. No API key, same answer every run. This is what the evaluation measures.
  * LLM: pass a LangChain chat model (e.g. Gemini). The supervisor uses structured output, each
    agent calls its own tools in a tool-calling loop, and the composer writes the answer from the
    tool results only.
"""
import json
import os
import operator
import re
import time
from typing import Annotated, Literal, Optional, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from pydantic import BaseModel, Field

from . import ml_router, text2sql
from .retriever import search_sop
from .text import normalise
from .tools import INVENTORY_TOOLS, ORDER_TOOLS, find_transfer_options, inventory, orders
from .tools import check_stock, get_po_status, list_delayed_orders, list_low_stock, open_orders_for_sku

AGENTS = ("inventory", "orders", "analytics", "policy")
TOOLSETS = {"inventory": INVENTORY_TOOLS, "orders": ORDER_TOOLS, "analytics": [], "policy": [search_sop]}
MAX_TOOL_TURNS = 4


class State(TypedDict, total=False):
    question: str
    routes: list
    entities: dict
    findings: Annotated[list, operator.add]   # every agent appends its tool calls and results
    trace: Annotated[list, operator.add]
    answer: str


class Route(BaseModel):
    """Which specialist agents should handle the question."""
    routes: list[Literal["inventory", "orders", "analytics", "policy"]] = Field(
        description="inventory = stock of a specific SKU, low-stock lists, transfers; orders = specific purchase "
                    "orders, supplier delays, ETA; analytics = counts, totals, averages, rankings across the data "
                    "(answered with SQL); policy = what the SOP says we should do")


# ---------------- entity extraction and keyword routing (offline mode) ----------------

def _product_keywords():
    names = {r["sku"]: r["product"] for r in inventory()}
    token_skus = {}
    for sku, name in names.items():
        for t in re.findall(r"[a-z]{3,}", name.lower()):
            token_skus.setdefault(t, set()).add(sku)
    stop = {"safety"}  # "safety" would clash with "safety stock"
    return {t: next(iter(s)) for t, s in token_skus.items() if len(s) == 1 and t not in stop}


def extract_entities(question):
    q = question.lower()
    words = set(normalise(question).split())
    ent = {}
    if m := re.search(r"\bsku[- ]?(\d{3})\b", q):
        ent["sku"] = f"SKU-{m.group(1)}"
    else:
        for token, sku in _product_keywords().items():
            if token in words:
                ent["sku"] = sku
                break
    if m := re.search(r"\bpo[- ]?(\d{4})\b", q):
        ent["po_id"] = f"PO-{m.group(1)}"
    for wh in ("Pune", "Indore", "Chennai"):
        if wh.lower() in words:
            ent["warehouse"] = wh
    for sup in sorted({o["supplier"] for o in orders()}):
        if sup.split()[0].lower() in words:
            ent["supplier"] = sup
    for cat in sorted({r["category"] for r in inventory()}):
        if cat.lower() in words or cat.lower().rstrip("s") in words:
            ent["category"] = cat
    return ent


INVENTORY_WORDS = {"stock", "inventory", "reorder", "stockout", "cover", "transfer", "shortage", "low",
                   "replenish", "hand", "units", "quantity"}
ORDER_WORDS = {"order", "orders", "po", "pos", "delayed", "delay", "delays", "eta", "supplier", "suppliers",
               "shipment", "shipments", "transit", "arrive", "delivery", "delivered", "when"}
POLICY_WORDS = {"policy", "procedure", "should", "escalate", "escalation", "approval", "approve", "approves",
                "penalty", "sla", "guideline", "guidelines", "steps", "expedite", "who", "what", "set"}


ANALYTICS_WORDS = {"count", "number", "total", "sum", "average", "avg", "mean", "percentage", "percent", "share",
                   "top", "most", "highest", "lowest", "least", "longest", "per", "each"}


def wants_analytics(words, ent):
    ws = set(words)
    how_many = any(w == "how" and i + 1 < len(words) and words[i + 1] == "many" for i, w in enumerate(words))
    return (how_many or bool(ws & ANALYTICS_WORDS)) and not ent.get("sku") and not ent.get("po_id")


def keyword_route(question, ent):
    words = normalise(question).split()
    ws = set(words)
    if wants_analytics(words, ent):
        policy_too = bool(ws & POLICY_WORDS - {"what", "who", "set"})
        return ["analytics", "policy"] if policy_too else ["analytics"]
    routes = []
    asks_how = any(w == "how" and (i + 1 >= len(words) or words[i + 1] not in {"much", "many"})
                   for i, w in enumerate(words))
    policy = asks_how or bool(ws & POLICY_WORDS - {"what", "who", "set"}) or (
        bool(ws & {"what", "who"}) and not ent and not ws & (INVENTORY_WORDS | ORDER_WORDS))
    has_entity_question = bool(ent.get("sku") or ent.get("po_id") or ent.get("supplier"))
    if ws & INVENTORY_WORDS and not (policy and not has_entity_question and not ent.get("warehouse")):
        routes.append("inventory")
    if (ws & ORDER_WORDS or ent.get("po_id") or ent.get("supplier")) and not (
            policy and not has_entity_question and not ent.get("warehouse")):
        routes.append("orders")
    if ent.get("sku") and not routes and not policy:
        routes.append("inventory")
    if policy or not routes:
        routes.append("policy")
    return routes


def plan_calls(agent, question, ent):
    """Offline planner: which tool (and arguments) an agent uses for this question."""
    ws = set(normalise(question).split())
    wh = ent.get("warehouse", "")
    if agent == "inventory":
        if "transfer" in ws and ent.get("sku") and wh:
            return [(check_stock, {"sku": ent["sku"], "warehouse": wh}),
                    (find_transfer_options, {"sku": ent["sku"], "to_warehouse": wh})]
        if ent.get("sku"):
            return [(check_stock, {"sku": ent["sku"], "warehouse": wh})]
        return [(list_low_stock, {"warehouse": wh, "category": ent.get("category", "")})]
    if agent == "orders":
        if ent.get("po_id"):
            return [(get_po_status, {"po_id": ent["po_id"]})]
        if ent.get("sku"):
            return [(open_orders_for_sku, {"sku": ent["sku"], "warehouse": wh})]
        return [(list_delayed_orders, {"supplier": ent.get("supplier", ""), "warehouse": wh})]
    if agent == "analytics":
        return []  # handled in make_agent: Text2SQL
    return [(search_sop, {"query": question})]


# ---------------- graph ----------------

def build_graph(llm=None):
    def supervisor(state):
        q = state["question"]
        ent = extract_entities(q)
        if llm is None and ml_router.model_path():
            routes = ml_router.route(q)
        elif llm is None:
            routes = keyword_route(q, ent)
        else:
            routes = llm.with_structured_output(Route).invoke(
                [SystemMessage("Route this supply-chain question to one or more agents."), HumanMessage(q)]).routes
            routes = [r for r in AGENTS if r in routes] or ["policy"]
        return {"routes": routes, "entities": ent, "trace": [f"supervisor -> {', '.join(routes)}"]}

    def fan_out(state):
        return [Send(f"{r}_agent", state) for r in state["routes"]]

    def make_agent(name):
        tools = TOOLSETS[name]
        by_name = {t.name: t for t in tools}

        def agent(state):
            findings, trace = [], []
            if name == "analytics":
                res = text2sql.answer(state["question"], llm=llm)
                return {"findings": [{"agent": name, "tool": "text2sql", "args": {"question": state["question"]},
                                      "result": res}], "trace": [f"analytics: text2sql -> {res['sql']}"]}
            if llm is None:
                for t, args in plan_calls(name, state["question"], state["entities"]):
                    findings.append({"agent": name, "tool": t.name, "args": args, "result": t.invoke(args)})
                    trace.append(f"{name}: {t.name}({json.dumps(args)})")
                return {"findings": findings, "trace": trace}
            bound = llm.bind_tools(tools)
            msgs = [SystemMessage(f"You are the {name} agent in a supply-chain team. Use your tools to get "
                                  f"facts. Never guess numbers. Stop when you have what the question needs."),
                    HumanMessage(state["question"])]
            for _ in range(MAX_TOOL_TURNS):
                reply = bound.invoke(msgs)
                msgs.append(reply)
                if not reply.tool_calls:
                    break
                for call in reply.tool_calls:
                    t = by_name.get(call["name"])
                    result = t.invoke(call["args"]) if t else {"error": "unknown tool"}
                    findings.append({"agent": name, "tool": call["name"], "args": call["args"], "result": result})
                    trace.append(f"{name}: {call['name']}({json.dumps(call['args'])})")
                    msgs.append(ToolMessage(json.dumps(result, default=str), tool_call_id=call["id"]))
            return {"findings": findings, "trace": trace}
        return agent

    def composer(state):
        if llm is None:
            return {"answer": compose_offline(state["findings"])}
        facts = json.dumps(state["findings"], default=str)[:12000]
        reply = llm.invoke([SystemMessage("Answer the supply-chain question using ONLY these tool results. "
                                          "Quote SKUs, PO numbers and numbers exactly. Say if data is missing."),
                            HumanMessage(f"Question: {state['question']}\n\nTool results: {facts}")])
        return {"answer": text2sql.message_text(reply.content)}

    g = StateGraph(State)
    g.add_node("supervisor", supervisor)
    for name in AGENTS:
        g.add_node(f"{name}_agent", make_agent(name))
        g.add_edge(f"{name}_agent", "composer")
    g.add_node("composer", composer)
    g.add_edge(START, "supervisor")
    g.add_conditional_edges("supervisor", fan_out, [f"{n}_agent" for n in AGENTS])
    g.add_edge("composer", END)
    return g.compile()


def compose_offline(findings):
    lines = []
    for f in findings:
        res, tool = f["result"], f["tool"]
        if not res:
            lines.append(f"No matching records for {tool}({f['args']}).")
        elif tool in ("check_stock", "list_low_stock"):
            title = "Below reorder point:" if tool == "list_low_stock" else "Stock position:"
            lines.append(title)
            for r in res[:8]:
                flag = "BELOW reorder point" if r["below_reorder_point"] else "OK"
                lines.append(f"- {r['sku']} {r['product']} @ {r['warehouse']}: {r['on_hand']} on hand, "
                             f"reorder point {r['reorder_point']}, {r['days_of_cover']} days of cover ({flag})")
            if len(res) > 8:
                lines.append(f"- ...and {len(res) - 8} more")
        elif tool == "find_transfer_options":
            lines.append("Transfer options:")
            lines += [f"- {r['from_warehouse']} can send {r['transferable_units']} units" for r in res]
        elif tool in ("get_po_status", "list_delayed_orders", "open_orders_for_sku"):
            lines.append("Purchase orders:")
            for r in res[:8]:
                delay = f", {r['delay_days']} days late ({r['delay_reason']})" if r["status"] == "Delayed" else ""
                lines.append(f"- {r['po_id']} {r['sku']} from {r['supplier']} to {r['warehouse']}: "
                             f"{r['status']}, ETA {r['eta'] or '-'}{delay}")
            if len(res) > 8:
                lines.append(f"- ...and {len(res) - 8} more")
        elif tool == "text2sql":
            if "error" in res:
                lines.append(f"SQL failed: {res['error']}")
            else:
                lines.append(f"SQL: {res['sql']}")
                for row in res["rows"][:10]:
                    lines.append("- " + ", ".join(f"{c}={round(v, 2) if isinstance(v, float) else v}"
                                                  for c, v in zip(res["columns"], row)))
        elif tool == "search_sop":
            lines.append("From the SOPs:")
            for h in res[:2]:
                lines.append(f"- {h['doc']} ({h['section']}): {h['text'].split('. ', 2)[-1]}")
    return "\n".join(lines)


def ask(question, llm=None, graph=None):
    graph = graph or build_graph(llm)
    start = time.perf_counter()
    out = graph.invoke({"question": question, "findings": [], "trace": []})
    out["latency_ms"] = round((time.perf_counter() - start) * 1000, 2)
    return out


def gemini_llm(model: Optional[str] = None):
    """Gemini chat model for LLM mode. Needs GOOGLE_API_KEY in the environment."""
    from langchain_google_genai import ChatGoogleGenerativeAI
    return ChatGoogleGenerativeAI(model=model or os.environ.get("SCM_GEMINI_MODEL", "gemini-2.5-flash"), temperature=0)
