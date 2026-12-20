"""Patrol policy: the agent's decisions about where the drone goes next.

* At night, if it sees a person (not a guard) or an unregistered vehicle, or at
  any time if it sees smoke or fire, it holds the drone over that zone instead
  of moving on, for up to `max_hold_s`. Continuous observation turns a
  "seen once" into a measured dwell time and gets the alert out sooner.
* It will not start a hold below `min_battery_for_hold_pct`.
* Below `rtl_battery_pct` it orders a return to dock.

Every decision is logged as an event, so the reasoning is visible later.
"""
from __future__ import annotations

from datetime import datetime, timedelta

from .config import in_time_window, zone_name
from .memory import EntityMemory, hhmm
from .models import Event, FrameRecord


class PatrolPolicy:
    def __init__(self, cfg: dict, enabled: bool = True):
        self.cfg, self.enabled = cfg, enabled
        self.reset()

    def reset(self) -> None:
        self.hold_zone: str | None = None
        self.hold_started: datetime | None = None   # restarts when a new target appears
        self.hold_first: datetime | None = None     # never restarts: caps the total hold
        self.hold_targets: set[str] = set()
        self.quiet_frames = 0
        self.no_hold_until: dict[str, datetime] = {}
        self.rtl_sent = False

    def _interesting(self, rec: FrameRecord, memory: EntityMemory) -> dict[str, str]:
        """Entity id -> label for everything worth holding the drone for."""
        night = in_time_window(rec.t, self.cfg["night"])
        out = {}
        for d in rec.detections:
            e = memory.get(d.entity_id) if d.entity_id else None
            key = d.entity_id or d.label
            if d.kind == "hazard":
                out[key] = d.label
            elif night and d.kind == "person" and d.attrs.get("role") != "guard":
                out[key] = d.label
            elif night and d.kind == "vehicle" and e is not None and not e.whitelisted:
                out[key] = d.label
        return out

    def decide(self, rec: FrameRecord, memory: EntityMemory) -> tuple[list[tuple], list[Event]]:
        tele, zname = rec.telemetry, zone_name(rec.zone)
        if tele.battery_pct < self.cfg["rtl_battery_pct"]:
            if self.rtl_sent:
                return [], []
            self.rtl_sent = True
            reason = f"Battery {tele.battery_pct:.0f}% below {self.cfg['rtl_battery_pct']}%"
            return [("rtl", reason)], [Event(rec.t, "rtl", rec.zone, rec.frame_id,
                                             f"Drone returning to dock: {reason}, {hhmm(rec.t)}.")]
        if not self.enabled:
            return [], []

        targets = self._interesting(rec, memory)
        events: list[Event] = []
        if targets and self.hold_zone == rec.zone and tele.battery_pct < self.cfg["min_battery_for_hold_pct"]:
            self.hold_zone = None
            events.append(Event(rec.t, "drone_tasking", rec.zone, rec.frame_id,
                                f"Battery {tele.battery_pct:.0f}% too low to keep holding over {zname}; resuming patrol, {hhmm(rec.t)}.",
                                details={"decision": "release", "why": "battery"}))
            return [("release", "battery")], events
        if targets and tele.battery_pct >= self.cfg["min_battery_for_hold_pct"] \
                and rec.t >= self.no_hold_until.get(rec.zone, datetime.min):
            self.quiet_frames = 0
            labels = sorted(set(targets.values()))
            if self.hold_zone != rec.zone:
                self.hold_zone, self.hold_started, self.hold_first = rec.zone, rec.t, rec.t
                self.hold_targets = set(targets)
                events.append(Event(rec.t, "drone_tasking", rec.zone, rec.frame_id,
                                    f"Holding drone over {zname} to watch {', '.join(labels)}, {hhmm(rec.t)}.",
                                    details={"decision": "hold", "targets": labels}))
            elif set(targets) - self.hold_targets:
                # A new target turned up during the hold: give it its own observation time,
                # within an overall cap of twice the normal hold.
                new = [targets[k] for k in set(targets) - self.hold_targets]
                self.hold_targets |= set(targets)
                self.hold_started = rec.t
                events.append(Event(rec.t, "drone_tasking", rec.zone, rec.frame_id,
                                    f"New target over {zname} ({', '.join(sorted(new))}); extending hold, {hhmm(rec.t)}.",
                                    details={"decision": "extend", "targets": new}))
            within = (rec.t - self.hold_started).total_seconds() < self.cfg["max_hold_s"]
            under_cap = (rec.t - self.hold_first).total_seconds() < 2 * self.cfg["max_hold_s"]
            if within and under_cap:
                return [("hold", 30, f"watching {labels[0]}")], events
            # Hold limit reached: resume the route and do not re-hold here for 3 minutes.
            self.no_hold_until[rec.zone] = rec.t + timedelta(seconds=180)
            events.append(Event(rec.t, "drone_tasking", rec.zone, rec.frame_id,
                                f"Hold limit reached over {zname}; resuming patrol, {hhmm(rec.t)}.",
                                details={"decision": "release", "why": "max_hold"}))
            self.hold_zone = None
            return [("release", "max hold")], events

        if self.hold_zone == rec.zone:
            self.quiet_frames += 1
            if self.quiet_frames >= 2:  # two empty frames in a row: target has gone
                events.append(Event(rec.t, "drone_tasking", rec.zone, rec.frame_id,
                                    f"Target gone from {zname}; resuming patrol, {hhmm(rec.t)}.",
                                    details={"decision": "release", "why": "target_gone"}))
                self.hold_zone = None
                return [("release", "target gone")], events
            return [("hold", 15, "confirming target gone")], events
        return [], events
