"""Knowledge graph of the supply chain, built with NetworkX from the same two CSV files.

    (supplier) -SUPPLIES-> (sku) -STOCKED_IN-> (warehouse)
                             |---IN_CATEGORY-> (category)
    (po) -PLACED_WITH-> (supplier),  (po) -FOR_ITEM-> (sku),  (po) -SHIPS_TO-> (warehouse)

The graph answers questions that need several hops, such as "if this supplier stops, which items
have no other supplier and are already low?". SUPPLIES means the supplier appears on at least one
purchase order for that SKU; the data has no separate list of approved suppliers.
"""
from functools import lru_cache

import networkx as nx

from .tools import inventory, orders


def node(kind, name):
    return f"{kind}:{name}"


def name_of(node_id):
    return node_id.split(":", 1)[1]


@lru_cache(maxsize=1)
def build():
    g = nx.DiGraph()

    def add(kind, name, **attrs):
        g.add_node(node(kind, name), kind=kind, **attrs)
        return node(kind, name)

    for r in inventory():
        sku = add("sku", r["sku"], product=r["product"])
        g.add_edge(sku, add("warehouse", r["warehouse"]), rel="STOCKED_IN",
                   on_hand=r["on_hand"], reorder_point=r["reorder_point"])
        g.add_edge(sku, add("category", r["category"]), rel="IN_CATEGORY")
    for o in orders():
        sku, supplier = node("sku", o["sku"]), add("supplier", o["supplier"])
        po = add("po", o["po_id"], status=o["status"])
        g.add_edge(po, supplier, rel="PLACED_WITH")
        g.add_edge(po, sku, rel="FOR_ITEM")
        g.add_edge(po, add("warehouse", o["warehouse"]), rel="SHIPS_TO")
        g.add_edge(supplier, sku, rel="SUPPLIES")
    return g


def out(g, n, rel):
    return [v for _, v, d in g.out_edges(n, data=True) if d["rel"] == rel]


def into(g, n, rel):
    return [u for u, _, d in g.in_edges(n, data=True) if d["rel"] == rel]


def suppliers():
    return sorted(name_of(n) for n, d in build().nodes(data=True) if d["kind"] == "supplier")


def single_source_skus():
    """SKUs that only one supplier has ever been ordered from."""
    g = build()
    return sorted(name_of(n) for n, d in g.nodes(data=True)
                  if d["kind"] == "sku" and len(into(g, n, "SUPPLIES")) == 1)


def supplier_impact(supplier):
    """What is exposed if this supplier stops delivering. Returns None for an unknown supplier.

    Risk is high when the SKU has no other supplier and is below its reorder point somewhere,
    medium when only one of the two is true, and low otherwise.
    """
    g = build()
    start = next((node("supplier", s) for s in suppliers() if s.lower() == supplier.strip().lower()), None)
    if start is None:
        return None
    items = []
    for sku in out(g, start, "SUPPLIES"):
        others = sorted(name_of(s) for s in into(g, sku, "SUPPLIES") if s != start)
        low = sorted(name_of(w) for w in out(g, sku, "STOCKED_IN")
                     if g.edges[sku, w]["on_hand"] < g.edges[sku, w]["reorder_point"])
        open_pos = sorted(name_of(p) for p in into(g, sku, "FOR_ITEM")
                          if g.has_edge(p, start) and g.nodes[p]["status"] != "Delivered")
        risk = ("low", "medium", "high")[(not others) + bool(low)]
        items.append({"sku": name_of(sku), "product": g.nodes[sku]["product"], "risk": risk,
                      "other_suppliers": others, "low_stock_in": low, "open_orders": open_pos})
    rank = {"high": 0, "medium": 1, "low": 2}
    items.sort(key=lambda x: (rank[x["risk"]], x["sku"]))
    return {"supplier": name_of(start), "skus": len(items),
            "high_risk": sum(i["risk"] == "high" for i in items), "items": items}


def summary():
    g = build()
    kinds, rels = {}, {}
    for _, d in g.nodes(data=True):
        kinds[d["kind"]] = kinds.get(d["kind"], 0) + 1
    for _, _, d in g.edges(data=True):
        rels[d["rel"]] = rels.get(d["rel"], 0) + 1
    return {"nodes": g.number_of_nodes(), "edges": g.number_of_edges(), "node_kinds": kinds,
            "relations": rels, "single_source_skus": single_source_skus()}
