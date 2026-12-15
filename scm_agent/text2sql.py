"""Text2SQL for aggregate supply-chain questions ("how many", "average", "top 3", "per supplier").

The two CSVs are loaded into an in-memory SQLite database. SQL comes from either
  * an offline schema-aware generator (default): detects the table, aggregate, measure, filters,
    GROUP BY dimension and ORDER BY / LIMIT, and joins to inventory when a category is needed; or
  * an LLM (Gemini) given the schema and a few examples, with one retry when the SQL fails.
Every query goes through the same read-only guard before it runs.
"""
import csv
import re
import sqlite3
import threading
from datetime import date
from functools import lru_cache

from .text import normalise
from .tools import DATA

SCHEMA = """\
inventory(sku TEXT, product TEXT, category TEXT, warehouse TEXT, on_hand INT, avg_daily_demand INT,
          lead_time_days INT, safety_stock INT, reorder_point INT)
  -- one row per SKU per warehouse; low stock means on_hand < reorder_point
purchase_orders(po_id TEXT, sku TEXT, warehouse TEXT, supplier TEXT, quantity INT, order_date TEXT,
                promised_date TEXT, status TEXT, eta TEXT, delay_reason TEXT, delay_days INT)
  -- status is 'Delivered', 'In transit' or 'Delayed'; open = not 'Delivered';
  -- delay_days = eta - promised_date for Delayed orders, else 0
  -- category is only in inventory: join on sku (SELECT DISTINCT sku, category FROM inventory)
warehouses: Pune, Indore, Chennai"""

ALLOWED_ACTIONS = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION}
# One shared in-memory connection: build it once and run one query at a time (queries take < 1 ms).
_LOCK = threading.RLock()


@lru_cache(maxsize=1)
def _connection():
    con = sqlite3.connect(":memory:", check_same_thread=False)
    con.execute("CREATE TABLE inventory(sku TEXT, product TEXT, category TEXT, warehouse TEXT, on_hand INT, "
                "avg_daily_demand INT, lead_time_days INT, safety_stock INT, reorder_point INT)")
    con.execute("CREATE TABLE purchase_orders(po_id TEXT, sku TEXT, warehouse TEXT, supplier TEXT, quantity INT, "
                "order_date TEXT, promised_date TEXT, status TEXT, eta TEXT, delay_reason TEXT, delay_days INT)")
    with open(DATA / "inventory.csv", encoding="utf-8") as f:
        con.executemany("INSERT INTO inventory VALUES (?,?,?,?,?,?,?,?,?)",
                        [tuple(r.values()) for r in csv.DictReader(f)])
    with open(DATA / "purchase_orders.csv", encoding="utf-8") as f:
        rows = []
        for r in csv.DictReader(f):
            delay = ((date.fromisoformat(r["eta"]) - date.fromisoformat(r["promised_date"])).days
                     if r["status"] == "Delayed" else 0)
            rows.append(tuple(r.values()) + (delay,))
        con.executemany("INSERT INTO purchase_orders VALUES (?,?,?,?,?,?,?,?,?,?,?)", rows)
    con.commit()
    con.execute("PRAGMA query_only = ON")
    return con


class UnsafeSQL(ValueError):
    pass


def guard(sql):
    """Allow exactly one SELECT (or WITH ... SELECT) statement. Returns the cleaned SQL."""
    sql = sql.strip().rstrip(";").strip()
    if ";" in sql:
        raise UnsafeSQL("only one statement is allowed")
    if not re.match(r"(?is)^(select|with)\b", sql):
        raise UnsafeSQL("only SELECT queries are allowed")
    return sql


def connection():
    with _LOCK:
        return _connection()


def run_sql(sql, max_rows=50):
    sql = guard(sql)
    with _LOCK:
        return _run(connection(), sql, max_rows)


def _run(con, sql, max_rows):

    def authorizer(action, *_):
        return sqlite3.SQLITE_OK if action in ALLOWED_ACTIONS else sqlite3.SQLITE_DENY

    con.set_authorizer(authorizer)
    try:
        cur = con.execute(sql)
        rows = cur.fetchmany(max_rows)
        cols = [d[0] for d in cur.description]
    finally:
        con.set_authorizer(None)
    return {"sql": sql, "columns": cols, "rows": [list(r) for r in rows]}


# ---------------- offline generator ----------------

DIMENSIONS = {"supplier": "supplier", "suppliers": "supplier", "warehouse": "warehouse", "warehouses": "warehouse",
              "category": "category", "categories": "category", "status": "status",
              "reason": "delay_reason", "reasons": "delay_reason"}
INVENTORY_HINTS = {"stock", "inventory", "skus", "sku", "reorder", "lead", "demand", "shortfall", "hand", "low",
                   "short", "below", "under", "stockout", "items"}
ORDER_HINTS = {"order", "orders", "po", "pos", "purchase", "delayed", "delay", "delays", "transit", "delivered",
               "supplier", "suppliers", "quantity", "ordered", "open", "pending", "incoming", "reason", "reasons"}
DESC = {"most", "highest", "longest", "largest", "maximum", "max", "biggest", "top"}
ASC = {"lowest", "least", "fewest", "minimum", "min", "smallest", "shortest"}


def generate_sql(question):
    from .graph import extract_entities  # imported here to avoid a circular import

    text = normalise(question)
    words = text.split()
    ws = set(words)
    ent = extract_entities(question)
    if ent.get("category") and ent.get("supplier") and ent["category"].lower() in ent["supplier"].lower():
        del ent["category"]  # "Sagar Packaging" names a supplier, not the Packaging category

    inv_score = len(ws & INVENTORY_HINTS)
    ord_score = len(ws & ORDER_HINTS)
    table = "inventory" if inv_score > ord_score or (inv_score and not ord_score) else "purchase_orders"
    if table == "purchase_orders" and "units" in ws and "hand" in ws:
        table = "inventory"

    # GROUP BY: a dimension word that is not just naming a filter ("Pune warehouse")
    group = None
    for i, w in enumerate(words):
        if w in DIMENSIONS:
            prev = words[i - 1] if i else ""
            if prev in {"pune", "indore", "chennai"}:
                continue
            group = DIMENSIONS[w]
            break

    percent = bool(ws & {"percentage", "percent", "share", "rate"})
    avg = bool(ws & {"average", "avg", "mean"})
    total = bool(ws & {"total", "sum"})

    measure = None
    if table == "purchase_orders":
        if "delay" in ws and avg:
            measure = "delay_days"
        elif ws & {"quantity", "ordered", "units"} and (avg or total or ws & DESC):
            measure = "quantity"
    else:
        if "lead" in ws:
            measure = "lead_time_days"
        elif "demand" in ws:
            measure = "avg_daily_demand"
        elif "shortfall" in ws:
            measure = "reorder_point - on_hand"
        elif (avg or total) and ws & {"stock", "hand", "units"}:
            measure = "on_hand"

    join = table == "purchase_orders" and (group == "category" or ent.get("category"))
    col = (lambda c: f"p.{c}") if join else (lambda c: c)

    if percent:
        agg = f"100.0 * SUM({col('status')}='Delayed') / COUNT(*)"
    elif measure and avg:
        agg = f"AVG({col(measure) if ' ' not in measure else measure})"
    elif measure:
        agg = f"SUM({col(measure) if ' ' not in measure else measure})"
    elif table == "inventory" and ws & {"sku", "skus"}:
        agg = "COUNT(DISTINCT sku)"
    else:
        agg = "COUNT(*)"

    where = []
    if table == "purchase_orders":
        if not percent:
            if ws & {"delayed", "delay", "delays", "reason", "reasons"} or measure == "delay_days":
                where.append(f"{col('status')}='Delayed'")
            elif "transit" in ws:
                where.append(f"{col('status')}='In transit'")
            elif "delivered" in ws:
                where.append(f"{col('status')}='Delivered'")
            elif ws & {"open", "pending", "incoming"}:
                where.append(f"{col('status')} != 'Delivered'")
        if m := re.search(r"(?:more than|over|above|greater than) (\d+) days?", text):
            where.append(f"{col('delay_days')} > {m.group(1)}")
        if ent.get("supplier"):
            where.append(f"{col('supplier')}='{ent['supplier']}'")
        if ent.get("warehouse") and group != "warehouse":
            where.append(f"{col('warehouse')}='{ent['warehouse']}'")
        if ent.get("category"):
            where.append(f"i.category='{ent['category']}'")
    else:
        if ws & {"low", "below", "under", "short", "shortfall", "stockout"}:
            where.append("on_hand < reorder_point")
        if ent.get("category") and group != "category":
            where.append(f"category='{ent['category']}'")
        if ent.get("warehouse") and group != "warehouse":
            where.append(f"warehouse='{ent['warehouse']}'")

    source = ("purchase_orders p JOIN (SELECT DISTINCT sku, category FROM inventory) i ON p.sku = i.sku"
              if join else table)
    gcol = ("i.category" if group == "category" and join else col(group)) if group else None
    sql = f"SELECT {gcol + ', ' if gcol else ''}{agg} AS value FROM {source}"
    if where:
        sql += " WHERE " + " AND ".join(where)
    if gcol:
        sql += f" GROUP BY {gcol}"
        top = re.search(r"\btop (\d+)", text)
        if top:
            sql += f" ORDER BY {agg} DESC LIMIT {top.group(1)}"
        elif "which" in ws and ws & DESC:
            sql += f" ORDER BY {agg} DESC LIMIT 1"
        elif "which" in ws and ws & ASC:
            sql += f" ORDER BY {agg} ASC LIMIT 1"
        elif "top" in ws:
            sql += f" ORDER BY {agg} DESC LIMIT 5"
    return sql


# ---------------- LLM generator ----------------

FEW_SHOT = """Q: How many purchase orders are delayed?
SQL: SELECT COUNT(*) FROM purchase_orders WHERE status='Delayed'
Q: Total quantity ordered per warehouse
SQL: SELECT warehouse, SUM(quantity) FROM purchase_orders GROUP BY warehouse"""


def message_text(content):
    """Text of a chat reply. Newer Gemini models return a list of parts instead of one string."""
    if isinstance(content, str):
        return content
    return "".join(p if isinstance(p, str) else p.get("text", "") for p in content)


def llm_sql(llm, question, error=None, previous=None):
    prompt = (f"Write one SQLite SELECT query that answers the question. Schema:\n{SCHEMA}\n\n{FEW_SHOT}\n\n"
              f"Return only the SQL, no explanation.\nQ: {question}\nSQL:")
    if error:
        prompt += f"\n(Your previous query `{previous}` failed with: {error}. Fix it.)"
    text = message_text(llm.invoke(prompt).content)
    m = re.search(r"```(?:sql)?\s*(.+?)```", text, re.S)
    return (m.group(1) if m else text).strip()


def answer(question, llm=None):
    """Generate SQL, run it through the guard and return {sql, columns, rows} or {sql, error}."""
    if llm is None:
        sql = generate_sql(question)
        try:
            return run_sql(sql)
        except (sqlite3.Error, UnsafeSQL) as exc:
            return {"sql": sql, "error": str(exc)}
    sql, error = None, None
    for _ in range(2):
        sql = llm_sql(llm, question, error, sql)
        try:
            return run_sql(sql)
        except (sqlite3.Error, UnsafeSQL) as exc:
            error = str(exc)
    return {"sql": sql, "error": error}
