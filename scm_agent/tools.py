"""Read-only supply-chain tools. Each one is a LangChain tool, so an LLM agent can call it,
and a plain Python function, so the offline planner and the tests can call it too."""
import csv
from datetime import date
from functools import lru_cache
from pathlib import Path

from langchain_core.tools import tool

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
TODAY = date(2026, 12, 15)  # the synthetic data is generated for this date


@lru_cache(maxsize=1)
def inventory():
    with open(DATA / "inventory.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("on_hand", "avg_daily_demand", "lead_time_days", "safety_stock", "reorder_point"):
            r[k] = int(r[k])
    return rows


@lru_cache(maxsize=1)
def orders():
    with open(DATA / "purchase_orders.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["quantity"] = int(r["quantity"])
    return rows


def _same(a, b):
    return a is None or a == "" or str(a).strip().lower() == str(b).strip().lower()


def _stock_view(r):
    cover = r["on_hand"] / r["avg_daily_demand"]
    return {"sku": r["sku"], "product": r["product"], "warehouse": r["warehouse"], "on_hand": r["on_hand"],
            "reorder_point": r["reorder_point"], "days_of_cover": round(cover, 1),
            "below_reorder_point": r["on_hand"] < r["reorder_point"],
            "shortfall": max(0, r["reorder_point"] - r["on_hand"])}


def _delay_days(o):
    if not o["eta"]:
        return 0
    return (date.fromisoformat(o["eta"]) - date.fromisoformat(o["promised_date"])).days


def _po_view(o):
    return {"po_id": o["po_id"], "sku": o["sku"], "warehouse": o["warehouse"], "supplier": o["supplier"],
            "quantity": o["quantity"], "status": o["status"], "promised_date": o["promised_date"],
            "eta": o["eta"] or None, "delay_days": _delay_days(o) if o["status"] == "Delayed" else 0,
            "delay_reason": o["delay_reason"] or None}


# ---------- inventory agent tools ----------

@tool
def check_stock(sku: str, warehouse: str = "") -> list:
    """Stock position of one SKU: on hand, reorder point, days of cover. Leave warehouse empty for all warehouses."""
    return [_stock_view(r) for r in inventory() if r["sku"] == sku.upper() and _same(warehouse, r["warehouse"])]


@tool
def list_low_stock(warehouse: str = "", category: str = "") -> list:
    """SKUs whose on-hand stock is below the reorder point, lowest days of cover first."""
    rows = [_stock_view(r) for r in inventory()
            if r["on_hand"] < r["reorder_point"] and _same(warehouse, r["warehouse"]) and _same(category, r["category"])]
    return sorted(rows, key=lambda x: x["days_of_cover"])


@tool
def find_transfer_options(sku: str, to_warehouse: str) -> list:
    """Other warehouses that can send this SKU and still keep their own reorder point."""
    out = []
    for r in inventory():
        if r["sku"] == sku.upper() and not _same(to_warehouse, r["warehouse"]):
            spare = r["on_hand"] - r["reorder_point"]
            if spare > 0:
                out.append({"sku": r["sku"], "from_warehouse": r["warehouse"], "transferable_units": spare})
    return sorted(out, key=lambda x: -x["transferable_units"])


# ---------- order agent tools ----------

@tool
def get_po_status(po_id: str) -> list:
    """Status, ETA and any delay of one purchase order, e.g. PO-5012."""
    return [_po_view(o) for o in orders() if o["po_id"] == po_id.upper()]


@tool
def list_delayed_orders(supplier: str = "", warehouse: str = "") -> list:
    """Delayed purchase orders, longest delay first. Filter by supplier and/or warehouse."""
    rows = [_po_view(o) for o in orders()
            if o["status"] == "Delayed" and _same(supplier, o["supplier"]) and _same(warehouse, o["warehouse"])]
    return sorted(rows, key=lambda x: -x["delay_days"])


@tool
def open_orders_for_sku(sku: str, warehouse: str = "") -> list:
    """Purchase orders for this SKU that are not yet delivered (in transit or delayed)."""
    return [_po_view(o) for o in orders()
            if o["sku"] == sku.upper() and o["status"] != "Delivered" and _same(warehouse, o["warehouse"])]


INVENTORY_TOOLS = [check_stock, list_low_stock, find_transfer_options]
ORDER_TOOLS = [get_po_status, list_delayed_orders, open_orders_for_sku]
