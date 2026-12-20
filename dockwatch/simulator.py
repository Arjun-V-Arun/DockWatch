"""Closed-loop patrol simulator.

The drone flies a fixed route of zones during each patrol window, producing a
text frame every 15 s and a telemetry sample every 5 s. After every frame the
agent may send commands back:

    ("hold", seconds, reason)  stay over the current zone a little longer
    ("release", reason)        resume the route
    ("rtl", reason)            return to dock now (ends the patrol)

That loop is what makes this an agent rather than a log processor: what the
drone sees next depends on what the agent decided about what it saw before.
Pass `closed_loop=False` to ignore commands, which is the baseline the
evaluation compares against.
"""
from __future__ import annotations

import math
import random
from datetime import datetime, timedelta
from typing import Callable, Iterable

from .config import load_property
from .geo import to_latlon, zone_centroid
from .models import RawFrame, Telemetry
from .world import PatrolWindow, Scenario, describe

Command = tuple


class PatrolController:
    """Which zone the drone is over, honouring holds and return-to-dock."""

    def __init__(self, route: list[str], frames_per_look: int):
        self.route, self.frames_per_look = route, frames_per_look
        self.reset()

    def reset(self) -> None:
        self.i, self.k = 0, 0
        self.hold_until: datetime | None = None
        self.rtl = False

    @property
    def zone(self) -> str:
        return self.route[self.i]

    @property
    def next_zone(self) -> str:
        return self.route[(self.i + 1) % len(self.route)]

    @property
    def holding(self) -> bool:
        return self.hold_until is not None

    def apply(self, cmd: Command, t: datetime) -> None:
        if cmd[0] == "hold":
            until = t + timedelta(seconds=cmd[1])
            self.hold_until = max(self.hold_until or until, until)
        elif cmd[0] == "release":
            self.hold_until = None
        elif cmd[0] == "rtl":
            self.rtl = True

    def advance(self, t: datetime) -> None:
        """Called after each frame: move along the route unless holding."""
        if self.hold_until and t < self.hold_until:
            return
        self.hold_until = None
        self.k += 1
        if self.k >= self.frames_per_look:
            self.k = 0
            self.i = (self.i + 1) % len(self.route)


def _bearing(a: str, b: str) -> float:
    (x1, y1), (x2, y2) = zone_centroid(a), zone_centroid(b)
    return round((math.degrees(math.atan2(x2 - x1, y2 - y1)) + 360) % 360, 1)


def run(
    scenario: Scenario,
    on_frame: Callable[[RawFrame, list[Telemetry]], Iterable[Command]],
    on_patrol: Callable[[str, PatrolWindow, datetime], None] | None = None,
    closed_loop: bool = True,
) -> dict:
    """Fly every patrol window of the scenario. Returns counters for reporting."""
    cfg = load_property()["patrol"]
    rng = random.Random(scenario.seed)
    ctl = PatrolController(cfg["route"], cfg["frames_per_look"])
    step = timedelta(seconds=cfg["frame_interval_s"])
    drain_per_frame = cfg["battery_drain_pct_per_min"] * cfg["frame_interval_s"] / 60
    dock_lat, dock_lon = to_latlon(0, 0)
    frame_id, stats = 0, {"frames": 0, "hold_frames": 0, "rtl": 0}

    for w in scenario.windows:
        ctl.reset()
        battery, t = w.start_battery, w.start
        if on_patrol:
            on_patrol("start", w, t)
        while t < w.end and not ctl.rtl:
            zone = ctl.zone
            cx, cy = zone_centroid(zone)
            lat, lon = to_latlon(cx + rng.uniform(-3, 3), cy + rng.uniform(-3, 3))
            heading = _bearing(zone, ctl.next_zone)
            state = "hold" if ctl.holding else "patrol"
            samples = []
            for j in (2, 1, 0):  # three telemetry samples per frame, 5 s apart
                samples.append(Telemetry(
                    t=t - timedelta(seconds=5 * j), lat=lat, lon=lon, alt_m=cfg["altitude_m"],
                    heading_deg=heading, battery_pct=round(battery + drain_per_frame * j / 3, 1),
                    wind_mps=scenario.wind(t, rng), state=state))
            frame = RawFrame(frame_id=frame_id, t=t, source="sim", text=describe(scenario, zone, t, rng))
            commands = list(on_frame(frame, samples) or [])
            if closed_loop:
                for c in commands:
                    ctl.apply(c, t)
            stats["frames"] += 1
            stats["hold_frames"] += state == "hold"
            frame_id += 1
            battery -= drain_per_frame
            ctl.advance(t)
            t += step
        if ctl.rtl:
            stats["rtl"] += 1
        if on_patrol:
            on_patrol("end", w, t)
    stats["dock"] = (dock_lat, dock_lon)
    return stats


def export_text_frames(scenario: Scenario, closed_loop: bool = True) -> tuple[list[str], list[dict]]:
    """Run the simulation without an agent and return the raw inputs in the
    brief's format, e.g. "Frame 0412 | 2026-12-19 00:01:15 | a person ...".
    Used to show what the raw feed looks like."""
    frames, telemetry = [], []

    def on_frame(f: RawFrame, samples: list[Telemetry]):
        frames.append(f"Frame {f.frame_id:04d} | {f.t:%Y-%m-%d %H:%M:%S} | {f.text}")
        telemetry.extend({"t": s.t.isoformat(), "lat": round(s.lat, 6), "lon": round(s.lon, 6),
                          "alt_m": s.alt_m, "heading_deg": s.heading_deg, "battery_pct": s.battery_pct,
                          "wind_mps": s.wind_mps, "state": s.state} for s in samples)
        return []

    run(scenario, on_frame, closed_loop=closed_loop)
    return frames, telemetry
