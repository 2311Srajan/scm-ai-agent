# SCM AI Agent

**Live demo:** https://scm-ai-agent.onrender.com · **API docs:** https://scm-ai-agent.onrender.com/docs (Render free tier: the first request after it has been idle takes ~50 s to wake up)

A multi-agent assistant for supply-chain questions, built with **LangGraph**, **LangChain tools**, **Text2SQL** and a **FAISS vector store**, plus an **Apache Spark** supplier scorecard job.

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
    +-------------------------------> orders agent ------ get_po_status, list_delayed_orders, open_orders ---+
    |                                                                                                        |
    +-------------------------------> analytics agent --- Text2SQL over SQLite (read-only guard) -------------+--> composer --> answer
    |                                                                                                        |
    +-------------------------------> policy agent ------ search_sop (FAISS retrieval over SOP sections) -----/
```

| Agent | What it answers | Tools (read-only) |
|---|---|---|
| Inventory | Stock on hand, reorder point, days of cover, transfer options | `check_stock`, `list_low_stock`, `find_transfer_options` |
| Orders | PO status, ETA, delays and reasons, open orders per SKU | `get_po_status`, `list_delayed_orders`, `open_orders_for_sku` |
| Analytics (Text2SQL) | Counts, totals, averages, rankings: "which supplier has the most delayed orders?" | SQL on SQLite |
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

The LLM path is covered by a test that uses a scripted fake chat model (`tests/test_agents.py`). Gemini results on the held-out sets are in the next section; **all other evaluations below are for offline mode**.

## LLM mode vs offline mode (Gemini, held-out sets)

`bash run_llm_eval.sh` (or `python scripts/eval_llm.py`) runs the same held-out questions through **LLM mode**: Gemini routes with structured output, each agent calls its own tools in a tool-calling loop, and Text2SQL is written by the model. Scoring uses the same independent ground truth as offline mode. Prompts were not tuned on these questions, each question was asked once, and wrong answers were not retried.

| Held-out set | Offline (rule-based) | **Gemini 3.5 Flash Lite** | Gemini 3.6 Flash |
|---|---|---|---|
| Agent questions, fully correct (30) | 23/30 | **26/30** | not run (free-tier daily limit) |
| Agent routing exact match (30) | 22/30 | 22/30 | - |
| Text2SQL execution accuracy (15) | **14/15** | 11/15 | 11/15 |

Reports: `reports/eval_llm_set2.json`, `reports/eval_llm_text2sql.json`, `reports/eval_llm_text2sql_gemini-3.6-flash.json` (also logged in MLflow). Run on 2026-12-15 on the Gemini free tier; the 3.x Flash models ignore the temperature setting (fixed sampling), so a re-run can differ slightly.

**How to read this.**
- LLM mode answers more of the newly worded agent questions (26 vs 23). Its 4 misses are mostly *product names*: "welding rod", "drive chain", "gear pumps" need a SKU, and the tools only accept SKU codes. A product-lookup tool is the obvious next fix, and it is a tool-design gap rather than a model problem.
- For Text2SQL on this narrow schema the rule-based generator is still more accurate and runs in under 1 ms. Gemini's misses: a lowercase category value (`'electrical'` vs `'Electrical'`), a forgotten warehouse filter with a fraction instead of a percentage, and two queries that returned only the name without the value column (the strict row comparison counts those as wrong).
- Practical design: keep the deterministic path for questions it covers and use the LLM where wording is new.

## Prompt library

All LLM prompts live in [prompts/](prompts/) as versioned text files, with a registry of purpose, variables, change notes and test results. Released versions are locked by SHA-256, evaluation reports record the versions used, and `SCM_PROMPT_TEXT2SQL=v2` switches a version without a code change. `python scripts/eval_prompts.py` compares versions. Scores are in [prompts/README.md](prompts/README.md). On the 30 saved held-out answers, 29 contained only figures returned by the tools; the other added a correct total of its own.

## Text2SQL (analytics agent)

`scm_agent/text2sql.py` loads both tables into an in-memory SQLite database and turns aggregate questions into SQL:

```
"Percentage of orders delayed per supplier"
-> SELECT supplier, 100.0 * SUM(status='Delayed') / COUNT(*) AS value FROM purchase_orders GROUP BY supplier
```

- **Offline:** a schema-aware generator picks the table, aggregate (COUNT, COUNT DISTINCT, SUM, AVG, percentage), measure, filters, `GROUP BY`, `ORDER BY ... LIMIT`, and a join to `inventory` when an order question needs the category.
- **LLM mode:** Gemini gets the schema and two examples, writes the SQL, and gets one retry with the error message if it fails.
- **Read-only guard on both:** one statement only, must start with `SELECT`/`WITH`, the connection is `query_only`, and an SQLite authorizer denies anything other than reads. Tests check that `DROP`, `UPDATE` and stacked statements are refused.

**Execution accuracy** (`python scripts/eval_text2sql.py [--heldout]`): the generated SQL and a hand-written gold query are both run, and the results are compared.

| Set | Execution accuracy | SQL errors | p95 |
|---|---|---|---|
| Dev (25 questions, used while building) | 25/25 | 0 | 0.15 ms |
| Held out (15 questions, run once, no changes after) | **14/15** | 0 | 0.5 ms |

The held-out miss: "delayed by **over a week**" lost the `delay_days > 7` filter, because the generator only understands "N days". The dev set first scored 21/25; the two bugs it found (a `category` column used without the join, and "Sagar **Packaging**" read as a category filter) were fixed before the held-out run. Both sets were written before the generator, by the same author.

Adding the analytics route changed set 1 routing from 39/40 to 38/40: "cycle **count** variance rule" now also goes to analytics. The answer is still correct because the policy agent runs too.

## Apache Spark: supplier scorecard

`spark/supplier_scorecard.py` (PySpark, local mode; runs unchanged on Databricks):

1. Generates synthetic PO lines at scale inside Spark, with a different late-delivery rate per supplier.
2. Writes them as **Parquet partitioned by month**.
3. Computes per supplier and month: orders, on-time %, average delay of late orders and **p90 delay** (`percentile_approx`).
4. Flags **SLA breaches** with a window function (`lag`): below 90% on time for two consecutive months, the rule in `docs/sop/supplier-sla.md`.

Measured on a 2-core cloud VM, 5,000,000 rows: generate + write Parquet **10.2 s**, read + scorecard **3.1 s**, 66 supplier-months, 22 breach months flagged. Output: `reports/spark_supplier_scorecard.csv`. `tests/test_spark.py` checks the Spark numbers against pandas on 20,000 rows.

```bash
pip install -r requirements-spark.txt      # needs Java 17+
python spark/supplier_scorecard.py --rows 5000000
```

## Fine-tuned router (Hugging Face, run locally)

The evaluation shows the keyword router is the weak point (22/30 on set 2). `finetune/` fine-tunes **DistilBERT** as a multi-label router on 387 template-generated questions (none taken from the eval sets) and scores it against the keyword router on all four eval sets. Set `SCM_ROUTER_MODEL=models/router` to use it in the graph.

```bash
pip install -r finetune/requirements.txt
python finetune/make_router_data.py && python finetune/train_router.py
SCM_ROUTER_MODEL=models/router python scripts/eval.py --set 2
```

**Results** (Apple M-series GPU via MPS, 6 epochs, 53 s; `reports/router_finetune.json`, logged in MLflow):

| Question set | Routing, fine-tuned DistilBERT | Routing, keyword router | Fully correct answers, fine-tuned | Fully correct answers, keyword |
|---|---|---|---|---|
| Set 1 (40) | 33/40 | **38/40** | 35/40 | **40/40** |
| Set 2, held out (30) | **23/30** | 22/30 | **25/30** | 23/30 |
| Text2SQL dev (25) -> analytics | 23/25 | **25/25** | - | - |
| Text2SQL held out (15) -> analytics | 14/15 | **15/15** | - | - |

**How to read this.** The fine-tuned router does better on the held-out wording of set 2 (25/30 vs 23/30 fully correct), which is the gap it was built for. It does worse on set 1 and on the analytics questions, because 387 template questions do not cover that phrasing, and it is about 10x slower (p95 ~27 ms vs ~3 ms on a laptop). Overall routing is 93/110 vs 100/110 for the keyword router, so **the keyword router stays the default**, and the fine-tuned one is opt-in with `SCM_ROUTER_MODEL`. Next step: more varied training questions (including real user phrasing), then re-run both sets.

## DSPy: optimised Text2SQL (needs an LLM key)

`scm_agent/dspy_text2sql.py` is Text2SQL as a **DSPy** program (`ChainOfThought` over a typed signature). `scripts/dspy_text2sql.py` compiles it with **BootstrapFewShot** on the 25 dev questions, using execution match against the gold SQL as the metric, then scores zero-shot vs compiled on the 15 held-out questions. Unsafe SQL scores 0 because it goes through the same read-only guard.

```bash
pip install -r requirements-mlops.txt
export GOOGLE_API_KEY=...              # or SCM_DSPY_MODEL=openai/gpt-4o-mini + OPENAI_API_KEY
python scripts/dspy_text2sql.py
```

**Results** with a local model, no API key (`SCM_DSPY_MODEL=ollama_chat/qwen3.5:4b`, Ollama on a MacBook Air; `reports/dspy_text2sql.json`):

| Held-out Text2SQL (15 questions) | Execution accuracy |
|---|---|
| Qwen 3.5 4B, zero-shot `ChainOfThought` | 11/15 |
| Qwen 3.5 4B, **DSPy BootstrapFewShot** (4 demos bootstrapped from the dev set) | **12/15** |
| Offline schema-aware generator (default) | 14/15 |

**How to read this.** DSPy's optimisation added one correct answer over the same model zero-shot. One held-out call failed with a server error from the local model and counts as wrong. The rule-based generator is still more accurate on this narrow schema and far faster (under 1 ms vs ~80 s per question on a laptop), so it stays the default; the LLM path matters for questions outside its patterns. A larger hosted model (e.g. Gemini via `GOOGLE_API_KEY`) is the next run.

## MLOps

- **Experiment tracking (MLflow):** every evaluation, the DSPy run and the fine-tuning run log parameters, metrics and report files to a local MLflow database, tagged with the git commit. `mlflow ui --backend-store-uri sqlite:///mlflow.db` compares runs.
- **Quality gate:** `scripts/quality_gate.py` fails CI if any score drops below `eval/thresholds.json` (set to the current baselines).
- **CI:** tests, four evaluations and the quality gate on every push; a separate Spark job.
- **Containerised serving:** Dockerfile + FastAPI with `/health`; deployment steps in `docs/deploy-aws.md`.

## Deployment

**Live on Render** (Docker, free instance, Singapore): https://scm-ai-agent.onrender.com, Swagger UI at `/docs`. Load test against the live URL from a browser in India (`reports/load_test_render.json`): 300 requests at concurrency 10, **0% errors**, p50 301 ms, p95 473 ms, p99 501 ms, 31 req/s, network round trip included, on a 0.1-CPU instance.

- `deploy/aws_ec2.sh`: launches an arm64 EC2 instance (t4g.small, ap-south-1 by default) whose user-data builds and runs the Docker image, waits for `/health`, then load-tests the live API with `scripts/load_test.py` and saves `reports/load_test_aws.json`. `deploy/aws_teardown.sh` terminates it. Manual steps: `docs/deploy-aws.md`.
- `infra/terraform/`: Terraform configuration (Linode provider) for one server and a firewall. CI runs `fmt`, `validate` and 4 tests against a mocked provider. It has not been applied to a real account.
- **Concurrency fix found by load testing:** the first parallel requests raced to build the SQLite database and the FAISS index and deadlocked after 7 requests. Both are now built once under a lock at API startup, and the shared SQLite connection is serialised. Local load test after the fix: 600 requests at concurrency 20, **0% errors**, p95 99.6 ms (`tests/test_agents.py::test_concurrent_cold_start_does_not_deadlock` guards it).

## Retrieval (vector store)

SOPs are split into one chunk per `##` section, each prefixed with its document title. Chunks are embedded with **LSA** (TF-IDF, then truncated SVD to 21 dimensions (22 SOP sections), L2-normalised) and stored in a **FAISS** index through LangChain's `FAISS` vector store. LSA runs fully offline and gives the same vectors every run; any LangChain `Embeddings` class (for example a sentence-transformer) can be passed to `build_store()` instead.

### LangChain vs LlamaIndex

`scm_agent/llamaindex_retriever.py` builds the same SOP search with **LlamaIndex**, on the same chunks and embeddings, and adds BM25 and a hybrid (FAISS + BM25, reciprocal rank fusion). `python scripts/eval_retrieval.py` tests retrieval alone, without the router:

| Retriever | Set 1 (12): hit@1 / hit@3 | Set 2 (8): hit@1 / hit@3 | Set 3, new (24): hit@1 / hit@3 | p50 |
|---|---|---|---|---|
| LangChain + FAISS (default) | 11 / 12 | 7 / 8 | 17 / 20 | ~0.4 ms |
| LlamaIndex, vector | 11 / 12 | 7 / 8 | 17 / 20 | ~0.7 ms |
| LlamaIndex, BM25 | 11 / 12 | 7 / 8 | 16 / 21 | ~0.2 ms |
| LlamaIndex, hybrid | **12 / 12** | 7 / 8 | 17 / **21** | ~1.4 ms |

**How to read this.** With the same embeddings the two frameworks return the same results, as they should. Hybrid search finds one more document in the top 3 on set 3 (21/24 vs 20/24), which is too small a gap to call a real improvement. The questions all systems miss share no words with the SOP ("damaged parts" vs "goods that fail quality inspection"), so semantic embeddings are the next step, not another framework. LangChain stays the default. `SCM_RETRIEVER=llamaindex` switches the agent to hybrid search.

**A bug the test found.** The first hybrid run scored 5/24 at hit@1 on set 3, below both of its parts. FAISS L2 returns a distance (lower is better), while the fusion step sorts scores high to low, so the worst vector matches came first. Using inner product on the normalised vectors fixed it, and a test now guards it. Set 3 was committed before the retriever was written; this fix is the only change made after the first run.

```bash
pip install -r requirements-llamaindex.txt
python scripts/eval_retrieval.py
```

## Knowledge graph

`scm_agent/knowledge_graph.py` builds a **NetworkX** graph from the same two CSV files: 155 nodes (suppliers, SKUs, purchase orders, warehouses, categories) and 473 edges.

```
(supplier) -SUPPLIES-> (sku) -STOCKED_IN-> (warehouse)
                         |---IN_CATEGORY-> (category)
(po) -PLACED_WITH-> (supplier),  (po) -FOR_ITEM-> (sku),  (po) -SHIPS_TO-> (warehouse)
```

It answers a question that needs several hops: **if this supplier stops, what is exposed?** From the supplier it walks to each SKU, back to any other supplier of that SKU, on to the warehouses where it is low, and to the open orders. Risk is *high* when the SKU has no other supplier and is below its reorder point in at least one warehouse, *medium* when one of the two is true, and *low* otherwise.

- `GET /graph`: size, relations, and the 7 of 20 SKUs that have only one supplier.
- `GET /graph/suppliers/{name}/impact`: for example, Sagar Packaging has 7 SKUs, 3 of them at high risk.
- The demo page has the same check under "What if a supplier stops?".

`tests/test_knowledge_graph.py` recomputes every supplier's result with pandas and compares them.

**Limits.** "Supplies" means the supplier appears on at least one purchase order, because the data has no list of approved suppliers. The graph is a separate endpoint: the agents do not query it yet. At this size pandas could answer the same question; the graph makes the hops explicit and would let new relations be added without new joins.

## Results

`python scripts/eval.py` and `python scripts/eval.py --set 2`. Ground truth is recomputed with pandas in the eval script, separately from the agents' tools, and compared with what the tools returned. Full output: [reports/](reports/).

| Measure | Set 1 (40 questions) | Set 2, held out (30 questions) |
|---|---|---|
| Fully correct answers | 40/40 | **23/30** |
| Routing exact match | 38/40 | 22/30 |
| Data tool checks correct | 33/33 | 21/25 |
| SOP retrieval hit@3 | 12/12 | 5/8 |
| SOP retrieval hit@1 | 11/12 | 4/8 |
| Multi-agent questions correct | 5/5 | 3/3 |
| Latency p50 / p95 (varies by run) | ~1.5 / ~3.5 ms | ~1.5 / ~3 ms |

**How to read this.** Set 1 was written together with the keyword router, so it flatters it. Set 2 was written afterwards in different words and run once, with no changes after. The drop from 40/40 to 23/30 is the real finding: the keyword router fails when people describe a problem in new words ("are we about to run out", "replenishment", "who pays for air freight"). In those cases it either sends the question to the wrong agent or treats a policy question as a data question. That is the gap the LLM supervisor is meant to close, and the next step is to measure it on set 2.

### Routing precision, recall and F1

`python scripts/eval_routing.py` scores the supervisor as a multi-label classifier (a question can need several agents), from the saved reports.

| Set | Precision | Recall | Micro F1 | Macro F1 |
|---|---|---|---|---|
| Offline, set 1 (40) | 0.957 | 1.000 | 0.978 | 0.989 |
| Offline, set 2, held out (30) | 0.765 | 0.788 | 0.776 | 0.767 |
| **Gemini, set 2, held out (30)** | 0.805 | **1.000** | **0.892** | 0.938 |

Exact match hid this: both modes score 22/30 on set 2, but they fail differently. The keyword router **misses** agents that are needed (7 times). Gemini never misses one, but calls 8 extra, which costs time and not correctness. No question in these sets needs the analytics agent, so it has no F1 here and is left out of the macro average; its Text2SQL sets are scored separately above.

### Other known limits

- The same author, working with an AI assistant, wrote the data, both question sets and the code.
- Over-routing: "Indore is low on stock..." also triggers the orders agent, and "cycle count" triggers analytics. The answer is still correct, but it does extra work.
- Retrieval sometimes ranks a document's "definition" section above the section that holds the steps.

## Run it

```bash
pip install -r requirements.txt
python scripts/make_data.py          # already committed; regenerates the same files
pytest -q                            # Spark, DSPy and LlamaIndex tests are skipped if not installed
python scripts/eval.py && python scripts/eval.py --set 2
python scripts/eval_routing.py
python scripts/eval_text2sql.py && python scripts/eval_text2sql.py --heldout
python scripts/quality_gate.py
uvicorn api.main:app                 # REST API, docs at http://localhost:8000/docs
```

```bash
curl -X POST localhost:8000/ask -H "Content-Type: application/json" \
     -d '{"question": "Can we transfer SKU-101 to Chennai?"}'
```

Or with Docker: `docker build -t scm-ai-agent . && docker run -p 8000:8000 scm-ai-agent`

CI (GitHub Actions) runs the tests and all four evaluations on every push, plus a separate Spark job (Java 21, 1M-row scorecard).

## Layout

| Path | Contents |
|---|---|
| `scm_agent/graph.py` | LangGraph supervisor, three agents, composer; offline planner and LLM tool-calling loop |
| `scm_agent/tools.py` | Read-only inventory and purchase-order tools (LangChain `@tool`) |
| `scm_agent/knowledge_graph.py` | NetworkX supplier, SKU, order and warehouse graph; supplier impact check |
| `scripts/eval_routing.py` | Routing precision, recall and F1 from the saved reports |
| `scm_agent/text2sql.py` | SQLite load, SQL generator, LLM SQL with retry, read-only guard |
| `scm_agent/retriever.py` | SOP chunking, LSA embeddings, FAISS vector store, `search_sop` tool |
| `scm_agent/llamaindex_retriever.py`, `scripts/eval_retrieval.py` | LlamaIndex vector, BM25 and hybrid retrieval, and the comparison with LangChain |
| `spark/` | PySpark supplier scorecard (Parquet, window functions) |
| `finetune/` | DistilBERT router: training-data generator and fine-tuning script |
| `scm_agent/dspy_text2sql.py`, `scripts/dspy_text2sql.py` | DSPy Text2SQL program and BootstrapFewShot optimisation |
| `scm_agent/tracking.py`, `scripts/quality_gate.py` | MLflow tracking, CI quality gate |
| `scm_agent/text.py` | Hinglish and typo normalisation |
| `api/main.py` | FastAPI service: `POST /ask`, `GET /graph`, `GET /graph/suppliers/{name}/impact`, `GET /health` |
| `data/`, `docs/sop/` | Synthetic inventory (20 SKUs x 3 warehouses), 120 POs, 8 SOPs |
| `eval/`, `scripts/eval.py`, `reports/` | Question sets, evaluation, results |
