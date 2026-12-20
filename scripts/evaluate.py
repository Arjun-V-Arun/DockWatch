"""Evaluation: closed loop vs open loop on the demo day, plus a sweep of random days.

    python scripts/evaluate.py            # 60 random days
    python scripts/evaluate.py --days 200

Writes data/sweep.json (shown in the dashboard) and prints a table for the report.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dockwatch.config import DATA_DIR  # noqa: E402
from dockwatch.evaluation import evaluate  # noqa: E402
from dockwatch.index import FrameIndex  # noqa: E402
from dockwatch.pipeline import Pipeline  # noqa: E402
from dockwatch.simulator import run  # noqa: E402
from dockwatch.world import random_scenario  # noqa: E402
from scripts.run_sim import build  # noqa: E402


def sweep(days: int, start_seed: int = 1000) -> dict:
    totals = {"days": days, "expected": 0, "observable": 0, "detected_observable": 0, "false_alarms": 0,
              "misses": []}
    for seed in range(start_seed, start_seed + days):
        scn = random_scenario(seed)
        ix = FrameIndex()
        pipe = Pipeline(ix)
        run(scn, pipe.process, pipe.on_patrol)
        pipe.finish()
        m = evaluate(ix, scn)
        totals["expected"] += m["expected"]
        totals["observable"] += m["observable"]
        totals["detected_observable"] += sum(r["detected"] for r in m["per_expected"] if r["observable"])
        totals["false_alarms"] += len(m["false_alarms"])
        totals["misses"] += [{"seed": seed, **r} for r in m["per_expected"] if r["observable"] and not r["detected"]]
    return totals


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=60)
    args = ap.parse_args()
    closed = build(closed_loop=True)["metrics"]
    opened = build(closed_loop=False)["metrics"]
    print(f"{'situation':<46}{'closed (s)':>12}{'open (s)':>10}")
    for c, o in zip(closed["per_expected"], opened["per_expected"]):
        print(f"{(c['note'] or c['rule_id'])[:45]:<46}{str(c['latency_s']):>12}{str(o['latency_s']):>10}")
    for name, m in (("closed", closed), ("open", opened)):
        print(f"{name}: precision {m['precision']:.2f}, recall {m['recall']:.2f}, "
              f"false alarms {len(m['false_alarms'])}, median latency {m['median_latency_s']} s")
    sw = sweep(args.days)
    (DATA_DIR / "sweep.json").write_text(json.dumps(sw, indent=2, default=str))
    print(f"Random sweep: {sw['days']} days, {sw['expected']} incidents, "
          f"{sw['detected_observable']}/{sw['observable']} observable detected, {sw['false_alarms']} false alarms")
    for miss in sw["misses"][:10]:
        print("  missed:", miss["seed"], miss["rule_id"], miss["zones"], miss["start"], miss["end"])
