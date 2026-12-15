"""Template-generated training questions for the router. Labels are multi-label over
inventory / orders / analytics / policy. None of the evaluation questions are used.

Run: python finetune/make_router_data.py   -> finetune/router_train.jsonl
"""
import itertools
import json
import random
from pathlib import Path

random.seed(1)
OUT = Path(__file__).resolve().parent / "router_train.jsonl"
EVAL = Path(__file__).resolve().parent.parent / "eval"

WH = ["Pune", "Indore", "Chennai"]
SKU = [f"SKU-{n}" for n in range(101, 121)]
PROD = ["bearings", "v-belts", "hydraulic hoses", "pressure valves", "copper wire", "MCBs", "LED panels", "boxes",
        "stretch film", "pallets", "lubricant", "gloves", "welding rods", "gear pumps", "sensors", "rollers",
        "hex bolts", "washers", "cable ties", "drive chains"]
SUP = ["Shakti Industrial", "Om Components", "Bharat Hydraulics", "Deccan Electricals", "Sagar Packaging", "Nova Fasteners"]
CAT = ["Mechanical", "Hydraulics", "Electrical", "Packaging", "Consumables", "Fasteners"]
PO = [f"PO-{n}" for n in range(5001, 5121)]

T = {
    ("inventory",): ["what is the stock of {sku} in {wh}", "{prod} kitna bacha hai {wh} mein", "is {wh} running short of {prod}",
                     "which items in {wh} need restocking", "anything close to stockout in {wh}?", "{cat} items low in {wh}",
                     "do we have enough {prod} at {wh}", "can {wh} get {sku} from another warehouse",
                     "on hand quantity for {sku}", "{wh} ka maal kam hai kya", "items below safety level in {wh}",
                     "which {cat} parts should we replenish", "move {prod} to {wh} from elsewhere?"],
    ("orders",): ["status of {po}", "{po} kab tak aayega", "when does {po} arrive", "is {po} stuck",
                  "late shipments from {sup}", "{sup} ke orders late hain kya", "pending deliveries for {wh}",
                  "which POs to {wh} are behind schedule", "incoming {prod} orders for {wh}",
                  "ETA of the {prod} shipment", "has {sup} missed any delivery dates", "show POs held up at {sup}"],
    ("analytics",): ["how many POs are late for {wh}", "count of orders by supplier", "total units ordered from {sup}",
                     "average delay for {sup}", "which supplier is late most often", "top 3 warehouses by open orders",
                     "number of low stock SKUs per warehouse", "mean lead time in {wh}", "share of {wh} orders that are late",
                     "sum of stock on hand per category", "rank suppliers by average delay", "orders per status",
                     "how many {cat} items are below reorder level"],
    ("policy",): ["what is the escalation process for late POs", "rules for raising a requisition", "who signs off big purchase requests",
                  "how is safety stock decided", "when do we expedite by air", "what does the SLA say about penalties",
                  "paperwork for moving stock between sites", "how often do we count A-class items",
                  "what to do with rejected goods", "late delivery penalty kya hai", "procedure for stock transfer",
                  "who pays extra freight when supplier is at fault"],
    ("inventory", "orders"): ["{prod} stock in {wh} and when the next delivery comes", "{sku} on hand plus open POs",
                              "{wh} low stock and late orders", "is {sku} short in {wh} and is a PO on the way"],
    ("orders", "policy"): ["{sup} is late again, how do we escalate", "{po} is delayed, what does the SOP say",
                           "late orders from {sup} and the penalty rule"],
    ("inventory", "policy"): ["{wh} is short on {prod}, should we transfer or reorder", "{cat} stock is low, what is the reorder rule"],
    ("analytics", "policy"): ["how many orders breached the SLA and what is the penalty"],
}


def fill(t):
    return t.format(wh=random.choice(WH), sku=random.choice(SKU), prod=random.choice(PROD), sup=random.choice(SUP),
                    cat=random.choice(CAT), po=random.choice(PO))


def main():
    banned = {json.loads(l)["question"].lower() for f in EVAL.glob("*.jsonl") for l in open(f, encoding="utf-8")}
    rows, seen = [], set()
    for labels, templates in T.items():
        for t, _ in itertools.product(templates, range(12)):
            q = fill(t)
            if random.random() < 0.3:
                q = q[0].upper() + q[1:] + ("" if q.endswith("?") else "?")
            if q.lower() in banned or q in seen:
                continue
            seen.add(q)
            rows.append({"text": q, "labels": list(labels)})
    random.shuffle(rows)
    OUT.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    print(f"{len(rows)} training questions -> {OUT}")


if __name__ == "__main__":
    main()
