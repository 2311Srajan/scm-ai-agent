# SCM AI Agent

A multi-agent assistant for supply-chain questions, built with **LangGraph**, **LangChain tools** and a **FAISS vector store**.

> **All data is SYNTHETIC.** Inventory, purchase orders, suppliers and SOPs were generated for this project (`scripts/make_data.py`, `docs/sop/`). Nothing is connected to a real ERP or WMS.

## The problem

Planners and buyers answer the same questions every day: what is about to run out, which purchase orders are late, can another warehouse cover a shortage, and what does the SOP say to do next. The answers sit in different places: stock tables, PO tables and policy documents.

## What it does

Ask a question in English or Hinglish, for example:

```
python -m scm_agent "Chennai low stock items and delayed orders for Chennai"
python -m scm_agent "PO 5040 kab aayega?"
python -m scm_agent "Om Components orders are late - how should we escalate?"
```

A **supervisor** decides which specialist agents are needed. They run **in parallel** (LangGraph `Send`), and a **composer** merges their results into one answer.

```
 question
    |
    v
 supervisor ----(Send, parallel)----> inventory agent --- check_stock, list_low_stock, find_transfer_options --\
    |                                                                                                        |
    +-------------------------------> orders agent ------ get_po_status, list_delayed_orders, open_orders ---+--> composer --> answer
    |                                                                                                        |
    +-------------------------------> policy agent ------ search_sop (FAISS retrieval over SOP sections) -----/
```

| Agent | What it answers | Tools (read-only) |
|---|---|---|
| Inventory | Stock on hand, reorder point, days of cover, transfer options | `check_stock`, `list_low_stock`, `find_transfer_options` |
| Orders | PO status, ETA, delays and reasons, open orders per SKU | `get_po_status`, `list_delayed_orders`, `open_orders_for_sku` |
| Policy (RAG) | What the SOP says: reorder, escalation, SLA, expediting, transfers | `search_sop` |

All tools are read-only. Nothing is ordered, transferred or sent.

## Two modes

| | Offline (default) | LLM mode |
|---|---|---|
| Supervisor | Keyword routing after Hinglish/typo normalisation | Gemini with structured output (`Route` schema) |
| Agents | Rule-based planner picks the tool and arguments | **Tool-calling loop**: Gemini calls the agent's own tools, up to 4 turns |
| Composer | Template answer from tool results | Gemini writes the answer **only from tool results** |
| Needs | Nothing | `GOOGLE_API_KEY` |

```bash
export GOOGLE_API_KEY=...            # optional, for LLM mode
python -m scm_agent "Which suppliers are delaying Pune?" --llm
```

The LLM path is covered by a test that uses a scripted fake chat model (`tests/test_agents.py`). **The evaluation below is for offline mode only**; LLM mode has not been benchmarked yet.

## Retrieval (vector store)

SOPs are split into one chunk per `##` section, each prefixed with its document title. Chunks are embedded with **LSA** (TF-IDF, then truncated SVD to 21 dimensions (22 SOP sections), L2-normalised) and stored in a **FAISS** index through LangChain's `FAISS` vector store. LSA runs fully offline and gives the same vectors every run; any LangChain `Embeddings` class (for example a sentence-transformer) can be passed to `build_store()` instead.

## Results

`python scripts/eval.py` and `python scripts/eval.py --set 2`. Ground truth is recomputed with pandas in the eval script, separately from the agents' tools, and compared with what the tools returned. Full output: [reports/](reports/).

| Measure | Set 1 (40 questions) | Set 2, held out (30 questions) |
|---|---|---|
| Fully correct answers | 40/40 | **23/30** |
| Routing exact match | 39/40 | 22/30 |
| Data tool checks correct | 33/33 | 21/25 |
| SOP retrieval hit@3 | 12/12 | 5/8 |
| SOP retrieval hit@1 | 11/12 | 4/8 |
| Multi-agent questions correct | 5/5 | 3/3 |
| Latency p50 / p95 | 1.6 / 3.3 ms | 1.4 / 2.8 ms |

**How to read this.** Set 1 was written together with the keyword router, so it flatters it. Set 2 was written afterwards in different words and run once, with no changes after. The drop from 40/40 to 23/30 is the real finding: the keyword router fails when people describe a problem in new words ("are we about to run out", "replenishment", "who pays for air freight"). In those cases it either sends the question to the wrong agent or treats a policy question as a data question. That is the gap the LLM supervisor is meant to close, and the next step is to measure it on set 2.

Other known limits:
- The same author, working with an AI assistant, wrote the data, both question sets and the code.
- Over-routing: "Indore is low on stock..." also triggers the orders agent. The answer is still correct, but it does extra work.
- Retrieval sometimes ranks a document's "definition" section above the section that holds the steps.

## Run it

```bash
pip install -r requirements.txt
python scripts/make_data.py          # already committed; regenerates the same files
pytest -q                            # 7 tests
python scripts/eval.py && python scripts/eval.py --set 2
uvicorn api.main:app                 # REST API, docs at http://localhost:8000/docs
```

```bash
curl -X POST localhost:8000/ask -H "Content-Type: application/json" \
     -d '{"question": "Can we transfer SKU-101 to Chennai?"}'
```

Or with Docker: `docker build -t scm-ai-agent . && docker run -p 8000:8000 scm-ai-agent`

CI (GitHub Actions) runs the tests and both evaluations on every push.

## Layout

| Path | Contents |
|---|---|
| `scm_agent/graph.py` | LangGraph supervisor, three agents, composer; offline planner and LLM tool-calling loop |
| `scm_agent/tools.py` | Read-only inventory and purchase-order tools (LangChain `@tool`) |
| `scm_agent/retriever.py` | SOP chunking, LSA embeddings, FAISS vector store, `search_sop` tool |
| `scm_agent/text.py` | Hinglish and typo normalisation |
| `api/main.py` | FastAPI service: `POST /ask`, `GET /health` |
| `data/`, `docs/sop/` | Synthetic inventory (20 SKUs x 3 warehouses), 120 POs, 8 SOPs |
| `eval/`, `scripts/eval.py`, `reports/` | Question sets, evaluation, results |
