"""Fail (exit 1) if any evaluation score in reports/ fell below eval/thresholds.json.
Run after the evaluations: python scripts/quality_gate.py"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    thresholds = json.loads((ROOT / "eval" / "thresholds.json").read_text())
    failures = 0
    for report, limits in thresholds.items():
        if report.startswith("_"):
            continue
        summary = json.loads((ROOT / report).read_text())["summary"]
        for metric, minimum in limits.items():
            got = int(str(summary[metric]).split("/")[0])
            ok = got >= minimum
            failures += not ok
            print(f"{'PASS' if ok else 'FAIL'}  {report}  {metric}: {got} (minimum {minimum})")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
