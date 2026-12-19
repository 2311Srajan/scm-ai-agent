"""REST API for the supply-chain agents. Run: uvicorn api.main:app  (docs at /docs)"""
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from scm_agent import knowledge_graph as kg
from scm_agent.graph import ask, build_graph, gemini_llm
from scm_agent.retriever import build_store
from scm_agent.text2sql import connection

app = FastAPI(title="SCM AI Agent", version="1.0")
USE_LLM = os.environ.get("SCM_USE_LLM") == "1" and bool(os.environ.get("GOOGLE_API_KEY"))
GRAPH = build_graph(gemini_llm() if USE_LLM else None)
kg.build()
build_store()  # warm up the FAISS index and SQLite database before the first request
connection()


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500)


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/health")
def health():
    return {"status": "ok", "mode": "llm" if USE_LLM else "offline"}


@app.post("/ask")
def ask_endpoint(body: Question):
    try:
        out = ask(body.question, graph=GRAPH)
    except Exception as exc:  # surface agent errors as 502, not a stack trace
        raise HTTPException(status_code=502, detail=f"Agent error: {exc}") from exc
    return {"routes": out["routes"], "trace": out["trace"], "answer": out["answer"],
            "findings": out["findings"], "latency_ms": out["latency_ms"]}


@app.get("/graph")
def graph_summary():
    """Size of the knowledge graph and the SKUs with only one supplier."""
    return {**kg.summary(), "suppliers": kg.suppliers()}


@app.get("/graph/suppliers/{name}/impact")
def graph_supplier_impact(name: str):
    """Which SKUs are exposed if this supplier stops delivering."""
    result = kg.supplier_impact(name)
    if result is None:
        raise HTTPException(status_code=404, detail=f"Unknown supplier. Choose one of: {', '.join(kg.suppliers())}")
    return result
