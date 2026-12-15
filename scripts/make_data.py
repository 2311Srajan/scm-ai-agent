"""Generate the SYNTHETIC supply-chain data used by the demo.

Run: python scripts/make_data.py
Writes data/inventory.csv and data/purchase_orders.csv. Same seed, same files.
"""
import csv
import random
from datetime import date, timedelta
from pathlib import Path

random.seed(42)
DATA = Path(__file__).resolve().parent.parent / "data"
TODAY = date(2026, 12, 15)  # fixed "today" so results are reproducible

WAREHOUSES = ["Pune", "Indore", "Chennai"]
PRODUCTS = [
    ("Bearing 6204", "Mechanical"), ("V-Belt A42", "Mechanical"), ("Hydraulic Hose 1/2in", "Hydraulics"),
    ("Pressure Valve PV-20", "Hydraulics"), ("Copper Wire 2.5mm", "Electrical"), ("MCB 32A", "Electrical"),
    ("LED Panel 40W", "Electrical"), ("Corrugated Box L", "Packaging"), ("Stretch Film 500mm", "Packaging"),
    ("Pallet Wooden 1200", "Packaging"), ("Lubricant ISO 68", "Consumables"), ("Safety Gloves L", "Consumables"),
    ("Welding Rod 3.15", "Consumables"), ("Gear Pump GP-5", "Hydraulics"), ("Proximity Sensor M18", "Electrical"),
    ("Conveyor Roller 50mm", "Mechanical"), ("Hex Bolt M12", "Fasteners"), ("Nylon Washer M10", "Fasteners"),
    ("Cable Tie 300mm", "Consumables"), ("Drive Chain 08B", "Mechanical"),
]
SUPPLIERS = ["Shakti Industrial", "Om Components", "Bharat Hydraulics", "Deccan Electricals", "Sagar Packaging", "Nova Fasteners"]
SUPPLIER_BY_CATEGORY = {
    "Mechanical": ["Shakti Industrial", "Om Components"], "Hydraulics": ["Bharat Hydraulics"],
    "Electrical": ["Deccan Electricals", "Om Components"], "Packaging": ["Sagar Packaging"],
    "Consumables": ["Om Components", "Sagar Packaging"], "Fasteners": ["Nova Fasteners", "Shakti Industrial"],
}
DELAY_REASONS = ["Transporter strike", "Supplier capacity shortfall", "Quality hold at supplier",
                 "Port congestion", "Raw material shortage", "Documentation mismatch (e-way bill)"]


def main():
    DATA.mkdir(exist_ok=True)
    inventory = []
    for i, (name, cat) in enumerate(PRODUCTS, start=1):
        sku = f"SKU-{100 + i}"
        for wh in WAREHOUSES:
            demand = random.randint(5, 60)          # units per day
            lead = random.randint(3, 21)            # supplier lead time, days
            safety = round(demand * random.uniform(2, 5))
            reorder_point = demand * lead + safety
            on_hand = max(0, round(reorder_point * random.uniform(0.2, 2.2)))
            inventory.append({"sku": sku, "product": name, "category": cat, "warehouse": wh,
                              "on_hand": on_hand, "avg_daily_demand": demand, "lead_time_days": lead,
                              "safety_stock": safety, "reorder_point": reorder_point})

    orders = []
    for n in range(1, 121):
        item = random.choice(inventory)
        supplier = random.choice(SUPPLIER_BY_CATEGORY[item["category"]])
        ordered = TODAY - timedelta(days=random.randint(2, 40))
        promised = ordered + timedelta(days=item["lead_time_days"])
        roll = random.random()
        if promised < TODAY and roll < 0.45:
            status, eta, reason = "Delivered", "", ""
        elif roll < 0.75:
            status = "In transit"
            eta = promised + timedelta(days=random.choice([0, 0, 0, 1]))
            reason = ""
            if eta < TODAY:
                eta = TODAY + timedelta(days=random.randint(0, 2))
        else:
            status = "Delayed"
            eta = max(promised, TODAY) + timedelta(days=random.randint(2, 12))
            reason = random.choice(DELAY_REASONS)
        orders.append({"po_id": f"PO-{5000 + n}", "sku": item["sku"], "warehouse": item["warehouse"],
                       "supplier": supplier, "quantity": random.choice([100, 200, 250, 500, 1000]),
                       "order_date": ordered.isoformat(), "promised_date": promised.isoformat(),
                       "status": status, "eta": eta.isoformat() if eta else "", "delay_reason": reason})

    for name, rows in [("inventory.csv", inventory), ("purchase_orders.csv", orders)]:
        with open(DATA / name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print(f"Wrote {len(inventory)} inventory rows and {len(orders)} purchase orders to {DATA}")


if __name__ == "__main__":
    main()
