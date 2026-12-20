import os
import sys
from datetime import datetime
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("DOCKWATCH_EMBEDDER", "tfidf")   # tests never download models
for k in ("GROQ_API_KEY", "GEMINI_API_KEY"):
    os.environ.pop(k, None)                            # tests never call an LLM

from dockwatch.geo import to_latlon, zone_centroid  # noqa: E402
from dockwatch.index import FrameIndex  # noqa: E402
from dockwatch.models import RawFrame, Telemetry  # noqa: E402
from dockwatch.pipeline import Pipeline  # noqa: E402


def tele_at(zone: str, t: datetime, battery: float = 90.0, wind: float = 4.0) -> Telemetry:
    lat, lon = to_latlon(*zone_centroid(zone))
    return Telemetry(t, lat, lon, 40, 0, battery, wind, "patrol")


class Feed:
    """Feeds hand-written frames into a fresh pipeline: feed.frame("00:01", "main_gate", "a person ...")."""

    def __init__(self, policy: bool = False):
        self.pipe = Pipeline(FrameIndex(), policy_enabled=policy)
        self.n = 0

    def frame(self, when: str, zone: str, text: str, day: int = 18, battery: float = 90.0, wind: float = 4.0):
        h, m = map(int, when.split(":")[:2])
        s = int(when.split(":")[2]) if when.count(":") == 2 else 0
        t = datetime(2026, 12, day, h, m, s)
        cmds = self.pipe.process(RawFrame(self.n, t, "sim", text=text), [tele_at(zone, t, battery, wind)])
        self.n += 1
        return cmds

    @property
    def alerts(self):
        return self.pipe.all_alerts

    @property
    def events(self):
        return self.pipe.all_events

    def rules_fired(self):
        return [a.rule_id for a in self.alerts]


@pytest.fixture
def feed():
    return Feed()
