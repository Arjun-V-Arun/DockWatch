"""Plain data records that flow through the pipeline.

frame + telemetry -> FrameRecord (with Detections) -> Events -> Alerts
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class Telemetry:
    t: datetime
    lat: float
    lon: float
    alt_m: float
    heading_deg: float
    battery_pct: float
    wind_mps: float
    state: str  # docked | patrol | hold | rtl


@dataclass
class RawFrame:
    """What arrives from the drone: a frame id, a timestamp and either a text
    description (simulated) or an image plus the VLM's JSON (real video)."""
    frame_id: int
    t: datetime
    source: str  # "sim" or "video"
    text: str | None = None
    image_path: str | None = None
    vlm: dict | None = None


@dataclass
class Detection:
    kind: str                 # vehicle | person | animal | hazard | gate | unknown
    label: str                # human readable, e.g. "blue Ford F150"
    attrs: dict = field(default_factory=dict)
    action: str | None = None
    text: str = ""            # the clause it came from
    entity_id: str | None = None


@dataclass
class FrameRecord:
    frame_id: int
    t: datetime
    source: str
    zone: str
    telemetry: Telemetry
    description: str
    detections: list[Detection]
    image_path: str | None = None


@dataclass
class Event:
    t: datetime
    type: str                 # arrived | moved | departed | drone_tasking | rtl | patrol_start | patrol_end
    zone: str
    frame_id: int | None
    message: str
    entity_id: str | None = None
    label: str | None = None
    details: dict = field(default_factory=dict)


@dataclass
class Alert:
    t: datetime
    rule_id: str
    severity: str
    category: str
    zone: str
    frame_id: int | None
    message: str
    recommendation: str
    entity_id: str | None = None
    label: str | None = None
    explanation: str | None = None
    status: str = "open"
