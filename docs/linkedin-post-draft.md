I tested my own AI agent on questions I wrote after building it. The score dropped from 40/40 to 23/30.

That gap was the most useful result of the project.

SCM AI Agent is a LangGraph multi-agent assistant for supply-chain questions: inventory, purchase orders, Text2SQL analytics and RAG over SOPs. What I learned from evaluating it honestly:

- My keyword router looked perfect on the questions I built it with, and failed on new wording ("are we about to run out?").
- A fine-tuned DistilBERT router fixed some of that (25/30 vs 23/30 on held-out questions) but was worse overall (93 vs 100/110). So it ships as opt-in, not as the default.
- DSPy lifted a local 4B model from 11/15 to 12/15 on Text2SQL, but my rule-based generator still scored 14/15 and runs in under a millisecond.
- A load test found a real deadlock: the first parallel requests raced to build the index. Fixed, with a test so it cannot come back.

Every number is reproducible from the repo, and CI fails if any score drops.

Code: github.com/2311Srajan/scm-ai-agent

#GenAI #LLM #MLOps #LangGraph #Databricks
