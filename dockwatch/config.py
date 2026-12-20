"""Loads the property and rule configuration, and small time helpers."""
from __future__ import annotations

from datetime import datetime, time
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "config"
DATA_DIR = ROOT / "data"


@lru_cache(maxsize=None)
def load_property(path: str | None = None) -> dict:
    return yaml.safe_load(Path(path or CONFIG_DIR / "property.yaml").read_text())


@lru_cache(maxsize=None)
def load_rules(path: str | None = None) -> list[dict]:
    return yaml.safe_load(Path(path or CONFIG_DIR / "rules.yaml").read_text())["rules"]


def parse_hhmm(s: str) -> time:
    h, m = s.split(":")
    return time(int(h), int(m))


def in_time_window(t: datetime, window: str) -> bool:
    """True if t's clock time falls in "HH:MM-HH:MM". Windows may cross midnight."""
    start_s, end_s = window.split("-")
    start, end, now = parse_hhmm(start_s), parse_hhmm(end_s), t.time()
    if start <= end:
        return start <= now < end
    return now >= start or now < end


def zone_name(zone: str) -> str:
    z = load_property()["zones"].get(zone)
    return z["name"] if z else zone.replace("_", " ").title()


def zone_tags(zone: str) -> list[str]:
    z = load_property()["zones"].get(zone)
    return z.get("tags", []) if z else []
