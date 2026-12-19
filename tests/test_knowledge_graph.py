import pandas as pd
from fastapi.testclient import TestClient

from api.main import app
from scm_agent import knowledge_graph as kg
from scm_agent.tools import DATA

INV = pd.read_csv(DATA / "inventory.csv")
POS = pd.read_csv(DATA / "purchase_orders.csv")


def test_graph_has_every_record():
    s = kg.summary()
    assert s["node_kinds"] == {"sku": INV.sku.nunique(), "warehouse": INV.warehouse.nunique(),
                               "category": INV.category.nunique(), "po": len(POS), "supplier": POS.supplier.nunique()}
    assert s["relations"]["STOCKED_IN"] == len(INV)
    assert s["relations"]["PLACED_WITH"] == len(POS)


def test_single_source_skus_match_pandas():
    n = POS.groupby("sku").supplier.nunique()
    assert kg.single_source_skus() == sorted(n[n == 1].index)


def test_supplier_impact_matches_pandas_for_every_supplier():
    low = INV[INV.on_hand < INV.reorder_point]
    for sup in kg.suppliers():
        got = kg.supplier_impact(sup)
        mine = POS[POS.supplier == sup]
        assert {i["sku"] for i in got["items"]} == set(mine.sku)
        for i in got["items"]:
            others = sorted(set(POS[POS.sku == i["sku"]].supplier) - {sup})
            places = sorted(low[low.sku == i["sku"]].warehouse)
            opened = sorted(mine[(mine.sku == i["sku"]) & (mine.status != "Delivered")].po_id)
            assert (i["other_suppliers"], i["low_stock_in"], i["open_orders"]) == (others, places, opened)
            assert i["risk"] == ["low", "medium", "high"][(not others) + bool(places)]


def test_impact_api():
    client = TestClient(app)
    assert client.get("/graph").json()["node_kinds"]["supplier"] == 6
    r = client.get("/graph/suppliers/nova fasteners/impact")
    assert r.status_code == 200 and r.json()["supplier"] == "Nova Fasteners"
    assert client.get("/graph/suppliers/Nobody/impact").status_code == 404
