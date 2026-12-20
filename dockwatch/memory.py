"""Entity memory: who and what has been seen, and how many separate visits.

Detections are per frame. To say "the blue Ford F150 entered twice today" the
agent needs identity across frames and across patrols. Each detection gets a
signature (e.g. "vehicle:blue ford f150", or the plate when one is readable)
and is matched to an Entity with that signature.

The key idea is *absence evidence*. A new visit is only counted when the drone
has looked at the place where the entity was last seen and found it gone
(`miss_frames` frames in a row). So a car parked all day, seen on the 09:00 and
12:00 patrols, is one visit; a car seen leaving and later seen again is two.
Without that evidence, gaps between patrols would be guesswork.

Known limitation: entities that look identical (two workers in identical vests,
two blue F150s) share a signature and merge. A plate, a face crop or an
appearance embedding would separate them.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime

from .config import zone_name
from .models import Detection, Event, FrameRecord

PREFIX = {"vehicle": "V", "person": "P", "animal": "A", "hazard": "H", "gate": "G"}


@dataclass
class Visit:
    n: int
    start: datetime
    end: datetime
    zones: list[str]
    sightings: int = 1


@dataclass
class Entity:
    id: str
    kind: str
    label: str
    signature: str
    attrs: dict
    first_seen: datetime
    last_seen: datetime
    last_zone: str
    zone_since: datetime
    whitelisted: bool = False
    present: bool = True
    miss_streak: int = 0
    visits: list[Visit] = field(default_factory=list)

    @property
    def display(self) -> str:
        return self.label[:1].upper() + self.label[1:]

    def dwell_s(self, t: datetime) -> float:
        return (t - self.zone_since).total_seconds()


def signature(d: Detection, zone: str) -> str:
    if d.kind == "vehicle" and d.attrs.get("plate"):
        return f"vehicle:plate:{d.attrs['plate']}"
    if d.kind in ("hazard", "gate"):
        return f"{d.kind}:{d.label}:{zone}"   # hazards and the gate are tied to a place
    return f"{d.kind}:{d.label.lower()}"


def hhmm(t: datetime) -> str:
    return t.strftime("%H:%M")


class EntityMemory:
    def __init__(self, known_vehicles: list[str] | None = None, miss_frames: int = 3, rejoin_s: int = 900):
        self.known = {k.lower() for k in (known_vehicles or [])}
        self.miss_frames = miss_frames
        self.rejoin_s = rejoin_s   # reappearing within this many seconds = same visit, it just moved
        self.entities: dict[str, Entity] = {}
        self.by_sig: dict[str, str] = {}
        self._counter: Counter = Counter()

    def get(self, entity_id: str) -> Entity | None:
        return self.entities.get(entity_id)

    def present(self) -> list[Entity]:
        return [e for e in self.entities.values() if e.present]

    def _new_entity(self, d: Detection, sig: str, rec: FrameRecord) -> Entity:
        prefix = PREFIX.get(d.kind, "U")
        self._counter[prefix] += 1
        e = Entity(
            id=f"{prefix}{self._counter[prefix]}", kind=d.kind, label=d.label, signature=sig,
            attrs={k: v for k, v in d.attrs.items() if v}, first_seen=rec.t, last_seen=rec.t,
            last_zone=rec.zone, zone_since=rec.t,
            whitelisted=d.kind == "vehicle" and d.label.lower() in self.known,
        )
        self.entities[e.id] = e
        self.by_sig[sig] = e.id
        return e

    def observe(self, rec: FrameRecord) -> list[Event]:
        """Match this frame's detections to entities; return what changed."""
        events: list[Event] = []
        seen: set[str] = set()
        dup: Counter = Counter()
        zname = zone_name(rec.zone)

        for d in rec.detections:
            if d.kind == "unknown":
                continue
            sig = signature(d, rec.zone)
            dup[sig] += 1
            if dup[sig] > 1:                      # two identical-looking things in one frame
                sig = f"{sig}#{dup[sig]}"
            eid = self.by_sig.get(sig)
            e = self.entities.get(eid) if eid else None
            verb = "detected" if d.kind == "hazard" else "spotted"

            if e is None:
                e = self._new_entity(d, sig, rec)
                e.visits.append(Visit(1, rec.t, rec.t, [rec.zone], 0))
                msg = (f"{zname}: gate seen open, {hhmm(rec.t)}." if d.kind == "gate"
                       else f"{e.display} {verb} at {zname}, {hhmm(rec.t)}.")
                events.append(Event(rec.t, "arrived", rec.zone, rec.frame_id, msg, e.id, e.label,
                                    {"visit": 1, "action": d.action}))
            elif not e.present and (rec.t - e.last_seen).total_seconds() <= self.rejoin_s:
                # It left the zone we were watching but turned up again soon: same visit, it moved.
                e.present, e.zone_since = True, rec.t
                e.visits[-1].zones.append(rec.zone)
                events.append(Event(rec.t, "moved", rec.zone, rec.frame_id,
                                    f"{e.display} moved from {zone_name(e.last_zone)} to {zname}, {hhmm(rec.t)}.",
                                    e.id, e.label, {"from": e.last_zone, "action": d.action}))
            elif not e.present:
                n = len(e.visits) + 1
                e.visits.append(Visit(n, rec.t, rec.t, [rec.zone], 0))
                e.present, e.zone_since = True, rec.t
                events.append(Event(rec.t, "arrived", rec.zone, rec.frame_id,
                                    f"{e.display} {verb} at {zname}, {hhmm(rec.t)} (visit {n} today).",
                                    e.id, e.label, {"visit": n, "action": d.action}))
            elif e.last_zone != rec.zone:
                e.zone_since = rec.t
                e.visits[-1].zones.append(rec.zone)
                events.append(Event(rec.t, "moved", rec.zone, rec.frame_id,
                                    f"{e.display} moved from {zone_name(e.last_zone)} to {zname}, {hhmm(rec.t)}.",
                                    e.id, e.label, {"from": e.last_zone, "action": d.action}))

            e.last_seen, e.last_zone, e.miss_streak = rec.t, rec.zone, 0
            e.visits[-1].end = rec.t
            e.visits[-1].sightings += 1
            d.entity_id = e.id
            seen.add(e.id)

        # Absence evidence: we are looking at the zone where it was, and it is not there.
        for e in self.entities.values():
            if e.present and e.last_zone == rec.zone and e.id not in seen:
                e.miss_streak += 1
                if e.miss_streak >= self.miss_frames:
                    e.present = False
                    msg = (f"{zname}: gate closed again (last seen open {hhmm(e.last_seen)}), {hhmm(rec.t)}."
                           if e.kind == "gate" else
                           f"{e.display} no longer at {zname} (last seen {hhmm(e.last_seen)}), {hhmm(rec.t)}.")
                    events.append(Event(rec.t, "departed", rec.zone, rec.frame_id, msg,
                                        e.id, e.label, {"last_seen": e.last_seen.isoformat()}))
        return events
