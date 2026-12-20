"""The pipeline that ties everything together, one frame at a time:

    telemetry  -> aligned by timestamp -> which zone the drone is over
    frame      -> perception -> detections
    detections -> entity memory -> events (arrived / moved / departed)
    everything -> rule engine -> alerts
    everything -> patrol policy -> commands back to the drone (hold / release / rtl)
    everything -> frame index (SQLite)

At the end of each patrol it writes a short summary, so the agent has context
for the whole day without rereading every frame.
"""
from __future__ import annotations

import bisect
from collections import Counter
from datetime import datetime

from .config import load_property, load_rules, zone_name
from .geo import zone_at
from .index import FrameIndex
from .memory import EntityMemory, hhmm
from .models import Alert, Event, FrameRecord, RawFrame, Telemetry
from .perception import TextPerception, detections_from_vlm
from .policy import PatrolPolicy
from .rules import RuleEngine

SEVERITY_ORDER = {"critical": 0, "high": 1, "medium": 2, "low": 3, "info": 4}


class Pipeline:
    def __init__(self, index: FrameIndex | None = None, policy_enabled: bool = True,
                 rules: list[dict] | None = None):
        prop = load_property()
        self.index = index or FrameIndex()
        self.memory = EntityMemory([v["label"] for v in prop.get("known_vehicles", [])])
        self.rules = RuleEngine(rules or load_rules())
        self.policy = PatrolPolicy(prop["patrol"], enabled=policy_enabled)
        self.text = TextPerception()
        self._tele: list[Telemetry] = []
        self._tele_t: list[datetime] = []
        self._window: dict = {}
        self.all_alerts: list[Alert] = []
        self.all_events: list[Event] = []

    # -------- telemetry alignment --------
    def ingest_telemetry(self, samples: list[Telemetry]) -> None:
        """Keep telemetry sorted by time, even if samples arrive out of order."""
        for s in samples:
            i = bisect.bisect(self._tele_t, s.t)
            self._tele_t.insert(i, s.t)
            self._tele.insert(i, s)
        self.index.add_telemetry(samples)

    def telemetry_at(self, t: datetime) -> Telemetry:
        """Latest telemetry at or before t (or the first one after, if none yet)."""
        if not self._tele:
            raise ValueError("no telemetry received yet")
        i = bisect.bisect_right(self._tele_t, t) - 1
        return self._tele[max(i, 0)]

    # -------- the per-frame step --------
    def process(self, raw: RawFrame, samples: list[Telemetry] | None = None) -> list[tuple]:
        if samples:
            self.ingest_telemetry(samples)
        tele = self.telemetry_at(raw.t)
        zone = zone_at(tele.lat, tele.lon)
        if raw.text is not None:
            dets, desc = self.text.perceive(raw.text), raw.text
        else:
            vlm = raw.vlm or {}
            dets, desc = detections_from_vlm(vlm), vlm.get("description", "")
        rec = FrameRecord(raw.frame_id, raw.t, raw.source, zone, tele, desc, dets, raw.image_path)

        events = self.memory.observe(rec)
        alerts = self.rules.evaluate(rec, self.memory)
        commands, policy_events = self.policy.decide(rec, self.memory)
        events += policy_events

        self.index.add_frame(rec)
        self.index.add_events(events)
        self.index.add_alerts(alerts)
        self.all_events += events
        self.all_alerts += alerts
        if self._window:
            w = self._window
            w["frames"] += 1
            w["zones"][zone] += 1
            w["events"] += events
            w["alerts"] += alerts
        return commands

    # -------- patrol boundaries --------
    def on_patrol(self, kind: str, window, t: datetime) -> None:
        if kind == "start":
            self.policy.reset()
            self._window = {"start": window.start, "frames": 0, "zones": Counter(), "events": [], "alerts": []}
            ev = Event(t, "patrol_start", "dock", None, f"Patrol started, {hhmm(t)}.")
            self.index.add_events([ev])
            return
        w = self._window
        ev = Event(t, "patrol_end", "dock", None, f"Patrol ended, {hhmm(t)}.")
        self.index.add_events([ev])
        self.index.add_summary("patrol", w["start"], t, self.patrol_summary(w, t))
        self.index.save_entities(self.memory)
        self.index.commit()
        self._window = {}

    def patrol_summary(self, w: dict, end: datetime) -> str:
        """A deterministic, factual summary of one patrol (the LLM may rephrase it later)."""
        alerts = sorted(w["alerts"], key=lambda a: (SEVERITY_ORDER.get(a.severity, 9), a.t))
        arrivals = [e for e in w["events"] if e.type == "arrived"]
        tasking = [e for e in w["events"] if e.type in ("drone_tasking", "rtl")]
        present = [e for e in self.memory.present() if e.kind in ("vehicle", "person")]
        parts = [f"Patrol {hhmm(w['start'])} to {hhmm(end)}: {w['frames']} frames over "
                 f"{len(w['zones'])} zones."]
        if alerts:
            parts.append(f"{len(alerts)} alert(s): " + "; ".join(f"[{a.severity}] {a.message.rstrip('.')}" for a in alerts[:5]) + ".")
        else:
            parts.append("No alerts.")
        if arrivals:
            labels = Counter(e.label for e in arrivals)
            parts.append("Arrivals: " + ", ".join(f"{k}" + (f" x{v}" if v > 1 else "") for k, v in labels.most_common(8)) + ".")
        if tasking:
            parts.append("Drone decisions: " + " ".join(e.message for e in tasking[:6]))
        if present:
            parts.append("Still on site at end: " + ", ".join(f"{e.label} ({zone_name(e.last_zone)})" for e in present[:8]) + ".")
        return " ".join(parts)

    def finish(self) -> None:
        self.index.save_entities(self.memory)
        self.index.commit()
