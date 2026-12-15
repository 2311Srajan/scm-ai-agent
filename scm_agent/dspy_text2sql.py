"""Text2SQL as a DSPy program, optimised with BootstrapFewShot.

Instead of a hand-written prompt, DSPy compiles the program: it runs the LLM on the dev questions,
keeps the traces whose SQL returns the same rows as the gold query (the metric), and uses them as
few-shot demonstrations. The compiled program is saved and scored on the held-out set.

Needs an LLM: GOOGLE_API_KEY (Gemini) by default, or any LiteLLM model via SCM_DSPY_MODEL.
Run: python scripts/dspy_text2sql.py
"""
import dspy

from .text2sql import SCHEMA, UnsafeSQL, run_sql


class QuestionToSQL(dspy.Signature):
    """Write one read-only SQLite SELECT query that answers a supply-chain question."""

    db_schema: str = dspy.InputField(desc="tables, columns and business rules")
    question: str = dspy.InputField()
    sql: str = dspy.OutputField(desc="a single SQLite SELECT statement, no explanation")


class Text2SQL(dspy.Module):
    def __init__(self):
        super().__init__()
        self.generate = dspy.ChainOfThought(QuestionToSQL)

    def forward(self, question):
        sql = self.generate(db_schema=SCHEMA, question=question).sql
        return dspy.Prediction(sql=sql.strip().strip("`").removeprefix("sql").strip())


def _canon(rows):
    return sorted(tuple(round(v, 2) if isinstance(v, float) else v for v in r) for r in rows)


def execution_match(example, pred, trace=None):
    """1 if the predicted SQL returns the same rows as the gold SQL, else 0. Unsafe or broken SQL scores 0."""
    try:
        return int(_canon(run_sql(pred.sql)["rows"]) == _canon(run_sql(example.gold_sql)["rows"]))
    except (UnsafeSQL, Exception):
        return 0
