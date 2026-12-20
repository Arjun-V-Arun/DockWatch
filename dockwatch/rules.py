"""Rule engine: decides whether an alert fires. Rules live in config/rules.yaml.

Each frame, every rule is checked against every detection (with its entity's
memory: dwell time, visit count, whitelist) and against the drone telemetry.
A cooldown per (rule, entity, visit) stops one loitering person producing an
alert on every frame, while a genuine return visit can still alert again.
"""
from __future__ import annotations

from datetime import datetime

from .config import in_time_window, zone_name, zone_tags
from .memory import Entity, EntityMemory, hhmm
from .models import Alert, Detection, FrameRecord


class RuleEngine:
    def __init__(self, rules: list[dict]):
        self.rules = rules
        self.last_fired: dict[tuple[str, str], datetime] = {}

    def _cooling(self, key: tuple[str, str], t: datetime, cooldown_s: float) -> bool:
        last = self.last_fired.get(key)
        return last is not None and (t - last).total_seconds() < cooldown_s

    @staticmethod
    def matches(m: dict, d: Detection, e: Entity, rec: FrameRecord) -> bool:
        if "kinds" in m and d.kind not in m["kinds"]:
            return False
        if "labels_any" in m and not any(s in d.label.lower() for s in m["labels_any"]):
            return False
        if "zones" in m and rec.zone not in m["zones"]:
            return False
        if "zone_tags" in m and not set(m["zone_tags"]) & set(zone_tags(rec.zone)):
            return False
        if "time" in m and not in_time_window(rec.t, m["time"]):
            return False
        if "exclude_roles" in m and d.attrs.get("role") in m["exclude_roles"]:
            return False
        if m.get("unknown_vehicle") and (d.kind != "vehicle" or e.whitelisted):
            return False
        if "min_dwell_s" in m and e.dwell_s(rec.t) < m["min_dwell_s"]:
            return False
        if "min_visits" in m and len(e.visits) < m["min_visits"]:
            return False
        return True

    def evaluate(self, rec: FrameRecord, memory: EntityMemory) -> list[Alert]:
        alerts: list[Alert] = []
        tele = rec.telemetry
        for rule in self.rules:
            m = rule["match"]
            if "telemetry" in m:
                tm = m["telemetry"]
                hit = ("battery_lt" in tm and tele.battery_pct < tm["battery_lt"]) or \
                      ("wind_gt" in tm and tele.wind_mps > tm["wind_gt"])
                key = (rule["id"], "drone")
                if hit and not self._cooling(key, rec.t, rule.get("cooldown_s", 0)):
                    self.last_fired[key] = rec.t
                    ctx = {"time": hhmm(rec.t), "battery": int(tele.battery_pct), "wind": tele.wind_mps,
                           "zone_name": zone_name(rec.zone)}
                    alerts.append(self._alert(rule, rec, ctx))
                continue
            for d in rec.detections:
                e = memory.get(d.entity_id) if d.entity_id else None
                if e is None or not self.matches(m, d, e, rec):
                    continue
                key = (rule["id"], f"{e.id}:visit{len(e.visits)}")   # a new visit is a new episode
                if self._cooling(key, rec.t, rule.get("cooldown_s", 0)):
                    continue
                self.last_fired[key] = rec.t
                ctx = {"Label": e.display, "label": e.label, "zone_name": zone_name(rec.zone),
                       "time": hhmm(rec.t), "dwell_min": max(1, round(e.dwell_s(rec.t) / 60)),
                       "visits": len(e.visits), "first_seen": hhmm(e.first_seen)}
                alerts.append(self._alert(rule, rec, ctx, e))
        return alerts

    @staticmethod
    def _alert(rule: dict, rec: FrameRecord, ctx: dict, e: Entity | None = None) -> Alert:
        return Alert(
            t=rec.t, rule_id=rule["id"], severity=rule["severity"], category=rule.get("category", "security"),
            zone=rec.zone, frame_id=rec.frame_id,
            message=rule["message"].format(**ctx), recommendation=rule["recommendation"].format(**ctx),
            entity_id=e.id if e else None, label=e.label if e else None,
        )
