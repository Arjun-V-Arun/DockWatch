"""Evaluation against the scenario's ground truth.

For each expected alert we ask: was the situation ever in front of the camera
("observable"), did the agent raise the right rule in the right zone, and how
long after the situation began (latency)? Any alert that matches no expected
item is a false alarm.

Recall is reported twice: overall, and over observable situations only. The
gap between them is a coverage problem (the drone was elsewhere), not a
perception problem, and it is exactly what re-tasking the drone can fix.
"""
from __future__ import annotations

import statistics
from datetime import datetime, timedelta

from .index import FrameIndex
from .world import Scenario


def _dt(s: str) -> datetime:
    return datetime.fromisoformat(s)


def evaluate(index: FrameIndex, scenario: Scenario, tolerance_s: int = 120) -> dict:
    alerts = index.alerts()
    frames = index.frames()
    matched: set[int] = set()
    rows = []
    for gt in scenario.expected:
        end = gt.end + timedelta(seconds=tolerance_s)
        cands = [a for a in alerts if a["rule_id"] == gt.rule_id
                 and (gt.zones is None or a["zone"] in gt.zones)
                 and gt.start <= _dt(a["t"]) <= end]
        if gt.zones is None:
            observable = any(gt.start <= _dt(f["t"]) < gt.end for f in frames)
        else:
            observable = any(f["zone"] in gt.zones and gt.start <= _dt(f["t"]) < gt.end for f in frames)
        hit = cands[0] if cands else None
        ref = gt.earliest or gt.start
        latency = max(0, int((_dt(hit["t"]) - ref).total_seconds())) if hit else None
        matched.update(a["id"] for a in cands)
        rows.append({"rule_id": gt.rule_id, "note": gt.note, "zones": gt.zones, "start": gt.start.isoformat(),
                     "end": gt.end.isoformat(), "observable": observable, "detected": hit is not None,
                     "alert_time": hit["t"] if hit else None, "latency_s": latency,
                     "alert": hit["message"] if hit else None})
    false_alarms = [{"t": a["t"], "rule_id": a["rule_id"], "message": a["message"]}
                    for a in alerts if a["id"] not in matched]
    detected = sum(r["detected"] for r in rows)
    observable = [r for r in rows if r["observable"]]
    lats = [r["latency_s"] for r in rows if r["latency_s"] is not None]
    return {
        "expected": len(rows),
        "detected": detected,
        "alerts_total": len(alerts),
        "true_alerts": len(alerts) - len(false_alarms),
        "false_alarms": false_alarms,
        "precision": (len(alerts) - len(false_alarms)) / len(alerts) if alerts else 1.0,
        "recall": detected / len(rows) if rows else 1.0,
        "observable": len(observable),
        "recall_observable": sum(r["detected"] for r in observable) / len(observable) if observable else 1.0,
        "median_latency_s": int(statistics.median(lats)) if lats else None,
        "per_expected": rows,
    }
