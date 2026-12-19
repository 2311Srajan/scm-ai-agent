import json

from sklearn.metrics import precision_recall_fscore_support

from scripts.eval_routing import AGENTS, REPORTS, ROOT, routing_scores


def test_scores_by_hand():
    rows = [{"expected_routes": ["orders"], "routes": ["orders", "inventory"]},
            {"expected_routes": ["policy"], "routes": ["orders"]}]
    s = routing_scores(rows)
    assert (s["micro"]["tp"], s["micro"]["fp"], s["micro"]["fn"]) == (1, 2, 1)
    assert s["per_agent"]["orders"]["precision"] == 0.5 and s["per_agent"]["policy"]["recall"] == 0


def test_scores_match_sklearn_on_saved_reports():
    for file in REPORTS.values():
        rows = json.loads((ROOT / "reports" / file).read_text(encoding="utf-8"))["results"]
        y = [[a in r["expected_routes"] for a in AGENTS] for r in rows]
        x = [[a in r["routes"] for a in AGENTS] for r in rows]
        s = routing_scores(rows)
        p, r, f, _ = precision_recall_fscore_support(y, x, average="micro", zero_division=0)
        assert [s["micro"][k] for k in ("precision", "recall", "f1")] == [round(v, 3) for v in (p, r, f)]
        per = precision_recall_fscore_support(y, x, average=None, zero_division=0)
        f1s = [f1 for f1, support in zip(per[2], per[3]) if support]
        assert abs(s["macro_f1"] - sum(f1s) / len(f1s)) < 0.001
        assert s["per_agent"]["analytics"]["f1"] is None  # no question in these sets needs it
