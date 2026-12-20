"""The simulated property: who is where, and when.

A Scenario is a list of Actors (vehicles, people, animals, hazards, the gate),
each with time segments saying which zone it is in and what it is doing. The
simulator asks the world "what can the camera see over zone Z at time t?" and
turns the answer into a text frame such as
    "a blue Ford F150 pickup truck parked; a stray dog sniffing around"

The scenario also carries ground truth: the alerts a correct agent should raise.
That is what makes evaluation (precision, recall, latency) possible.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

DAY0 = date(2026, 12, 18)      # the simulated day runs 06:00 on DAY0 to 06:00 the next day


def at(hhmm: str, day0: date = DAY0) -> datetime:
    """Clock time on the simulated day. Times before 06:00 belong to the next calendar day."""
    h, m = map(int, hhmm.split(":"))
    d = day0 if h >= 6 else day0 + timedelta(days=1)
    return datetime(d.year, d.month, d.day, h, m)


@dataclass
class Segment:
    start: datetime
    end: datetime
    zone: str
    action: str


@dataclass
class Actor:
    id: str
    kind: str
    phrases: list[str]            # ways the camera might describe it (randomised wording)
    segments: list[Segment]


@dataclass
class PatrolWindow:
    start: datetime
    end: datetime
    start_battery: float = 100.0


@dataclass
class Expected:
    """One alert a correct agent should raise."""
    rule_id: str
    zones: list[str] | None        # None = not tied to a zone (telemetry rules)
    start: datetime                # when the situation begins
    end: datetime
    earliest: datetime | None = None   # when the rule's condition first becomes true (for latency)
    note: str = ""


@dataclass
class Scenario:
    name: str
    actors: list[Actor]
    windows: list[PatrolWindow]
    expected: list[Expected]
    high_wind: list[tuple[datetime, datetime]] = field(default_factory=list)
    miss_rate: float = 0.04       # chance the "camera" misses an object in a frame
    seed: int = 7

    def visible(self, zone: str, t: datetime) -> list[tuple[Actor, Segment]]:
        out = []
        for a in self.actors:
            for s in a.segments:
                if s.zone == zone and s.start <= t < s.end:
                    out.append((a, s))
        return out

    def wind(self, t: datetime, rng: random.Random) -> float:
        for a, b in self.high_wind:
            if a <= t < b:
                return round(13.2 + rng.uniform(-0.6, 0.9), 1)
        return round(3.5 + rng.uniform(-1.0, 2.0), 1)


EMPTY_PHRASES = {
    "main_gate": ["Main gate closed, no activity", "No one at the gate, barrier down", "Gate area empty"],
    "parking_lot": ["Parking area quiet, no movement", "No activity in the parking lot"],
    "office": ["Office block quiet, no one outside", "No activity around the office"],
    "north_fence": ["Fence line clear, no movement", "No activity along the north fence"],
    "fuel_store": ["Fuel store locked, no one around", "No activity at the fuel store"],
    "loading_dock": ["Loading bays empty, no movement", "No activity at the loading dock"],
    "garage": ["Garage shutters closed, no activity", "No movement around the garage"],
}


def describe(scn: Scenario, zone: str, t: datetime, rng: random.Random) -> str:
    """The text a camera over `zone` at time `t` would produce."""
    clauses = []
    for actor, seg in scn.visible(zone, t):
        if rng.random() < scn.miss_rate:
            continue  # simulated missed detection (occlusion, blur)
        clauses.append(f"{rng.choice(actor.phrases)} {seg.action}")
    if not clauses:
        return rng.choice(EMPTY_PHRASES.get(zone, ["No activity"]))
    return "; ".join(clauses)


def _seg(start: str, end: str, zone: str, action: str, day0: date = DAY0) -> Segment:
    return Segment(at(start, day0), at(end, day0), zone, action)


def default_windows(day0: date = DAY0, night_battery: float = 52.0) -> list[PatrolWindow]:
    return [
        PatrolWindow(at("06:00", day0), at("06:45", day0)),
        PatrolWindow(at("09:00", day0), at("10:00", day0)),
        PatrolWindow(at("12:00", day0), at("13:00", day0)),
        PatrolWindow(at("17:00", day0), at("17:45", day0)),
        PatrolWindow(at("21:00", day0), at("21:45", day0)),
        PatrolWindow(at("23:45", day0), at("00:30", day0)),
        # The 03:00 patrol starts on a half-charged battery (dock charging fault),
        # so the drone has to return early: a telemetry-driven safety scenario.
        PatrolWindow(at("03:00", day0), at("03:45", day0), start_battery=night_battery),
    ]


def background_actors(rng: random.Random, day0: date = DAY0) -> list[Actor]:
    """Normal life on site. None of this should raise an alert."""
    s = lambda a, b, z, act: _seg(a, b, z, act, day0)  # noqa: E731
    actors = [
        Actor("guard_day", "person", ["a security guard in uniform", "the uniformed security guard"],
              [s("06:00", "21:00", "main_gate", "at the gate booth")]),
        Actor("guard_night", "person", ["a security guard in uniform", "the uniformed security guard"],
              [s("21:00", "23:59", "office", "doing rounds by the office"),
               s("00:22", "00:29", "north_fence", "checking the fence with a torch"),
               s("00:29", "05:59", "office", "doing rounds by the office")]),
        Actor("staff_van", "vehicle", ["a white Toyota Hiace van"], [s("08:45", "17:30", "parking_lot", "parked")]),
        Actor("manager_car", "vehicle", ["a grey Honda City sedan"], [s("09:20", "18:40", "parking_lot", "parked")]),
        Actor("forklift", "vehicle", ["a yellow forklift"], [s("09:00", "17:00", "loading_dock", "moving pallets")]),
        Actor("worker_dock", "person", ["a worker in a hi-vis vest"],
              [s("09:00", "12:30", "loading_dock", "unloading boxes"),
               s("13:30", "17:00", "loading_dock", "stacking pallets")]),
        Actor("worker_fuel", "person", ["a worker in a hi-vis vest"],
              [s("12:35", "12:50", "fuel_store", "refuelling a jerry can")]),
        Actor("delivery", "vehicle", ["a white Tata Ace mini truck", "a white Tata Ace truck"],
              [s("09:30", "09:33", "main_gate", "entering"),
               s("09:33", "09:54", "loading_dock", "being unloaded"),
               s("09:54", "09:56", "main_gate", "leaving")]),
        Actor("dog", "animal", ["a stray dog"],
              [s("12:30", "12:45", "parking_lot", "sniffing around"),
               s("00:18", "00:26", "north_fence", "trotting along the fence")]),
    ]
    # A few random short walks by workers during the day, to make the data less tidy.
    for i in range(6):
        start = datetime.combine(day0, datetime.min.time()) + timedelta(hours=9, minutes=rng.randint(0, 470))
        zone = rng.choice(["office", "garage", "parking_lot"])
        dur = timedelta(minutes=rng.randint(3, 8))
        actors.append(Actor(f"walker_{i}", "person", ["a worker in a hi-vis vest"],
                            [Segment(start, start + dur, zone, rng.choice(["walking", "crossing the yard"]))]))
    return actors


def default_scenario(seed: int = 7, day0: date = DAY0) -> Scenario:
    """The demo day: normal site life plus seven incidents the agent should catch."""
    rng = random.Random(seed)
    s = lambda a, b, z, act: _seg(a, b, z, act, day0)  # noqa: E731
    incidents = [
        # An unregistered pickup visits twice; the second visit should be flagged.
        Actor("f150", "vehicle",
              ["a blue Ford F150 pickup truck", "a blue Ford F-150 pickup", "a blue pickup truck (Ford F150)"],
              [s("09:08", "09:11", "main_gate", "entering through the gate"),
               s("09:11", "09:40", "parking_lot", "parked"),
               s("09:40", "09:42", "main_gate", "leaving"),
               s("12:18", "12:21", "main_gate", "entering through the gate"),
               s("12:21", "12:52", "garage", "parked by the shutter"),
               s("12:52", "12:54", "main_gate", "leaving")]),
        Actor("smoke", "hazard", ["grey smoke", "thick grey smoke"],
              [s("17:20", "17:45", "garage", "rising from the garage roof")]),
        Actor("gate", "gate", ["the main gate"], [s("21:10", "21:45", "main_gate", "left open, no one around")]),
        Actor("intruder", "person",
              ["a person in a dark hoodie", "an individual in a dark hoodie", "a figure in a dark hoodie"],
              [s("23:58", "00:12", "main_gate", "standing near the gate, looking around"),
               s("00:13", "00:21", "north_fence", "crouching by the fence")]),
        Actor("night_sedan", "vehicle", ["a black sedan", "a black sedan with headlights off"],
              [s("03:04", "03:21", "loading_dock", "idling with the engine running")]),
        Actor("thief", "person", ["a person in a black jacket", "an individual in a black jacket"],
              [s("03:06", "03:17", "fuel_store", "near the fuel drums")]),
    ]
    expected = [
        Expected("repeat_unknown_vehicle", ["main_gate", "garage"], at("12:18", day0), at("12:54", day0),
                 note="Blue Ford F150, second visit"),
        Expected("high_wind", None, at("17:00", day0), at("17:45", day0), note="Gusts above 12 m/s"),
        Expected("fire_smoke", ["garage"], at("17:20", day0), at("17:45", day0), note="Smoke from the garage roof"),
        Expected("gate_open_after_hours", ["main_gate"], at("21:10", day0), at("21:45", day0), note="Gate left open"),
        Expected("night_loitering", ["main_gate"], at("23:58", day0), at("00:12", day0), earliest=at("00:00", day0),
                 note="Person in dark hoodie at the gate"),
        Expected("perimeter_night", ["north_fence"], at("00:13", day0), at("00:21", day0),
                 note="Same person moves to the fence"),
        Expected("vehicle_after_hours", ["loading_dock"], at("03:04", day0), at("03:21", day0),
                 note="Black sedan idling, lights off"),
        Expected("restricted_zone", ["fuel_store"], at("03:06", day0), at("03:17", day0),
                 note="Person in black jacket at the fuel drums"),
        Expected("low_battery", None, at("03:00", day0), at("03:45", day0), earliest=at("03:29", day0),
                 note="Half-charged battery drops below 20% about 03:29"),
    ]
    return Scenario(
        name="Demo day: 18 Dec 06:00 to 19 Dec 06:00",
        actors=background_actors(rng, day0) + incidents,
        windows=default_windows(day0),
        expected=expected,
        high_wind=[(at("17:00", day0), at("17:45", day0))],
        seed=seed,
    )


# ---------------------------------------------------------------------------
# Random scenarios, for tests with dynamic inputs
# ---------------------------------------------------------------------------

def random_scenario(seed: int, day0: date = DAY0) -> Scenario:
    """Normal site life plus 1 to 4 incidents at random times. Used by the tests
    to check that the agent behaves sensibly on inputs nobody hand-wrote."""
    rng = random.Random(seed)
    windows = default_windows(day0, night_battery=100.0)
    actors = background_actors(rng, day0)
    expected: list[Expected] = []
    night_windows = [w for w in windows if w.start.hour in (23, 3)]
    all_windows = windows

    def place(window: PatrolWindow, minutes: int) -> tuple[datetime, datetime]:
        span = int((window.end - window.start).total_seconds() // 60) - minutes - 1
        start = window.start + timedelta(minutes=rng.randint(1, max(1, span)))
        return start, start + timedelta(minutes=minutes)

    # Each incident gets its own look, so two incidents are two different people or vehicles.
    people = ["a person in a red jacket", "a man in a brown cap", "a woman in a green raincoat",
              "a person in an orange vest"]
    cars = ["a green Mahindra Bolero", "a red hatchback", "a silver van", "a maroon sedan"]
    smoke_zones = ["garage", "office", "loading_dock"]
    rng.shuffle(people)
    rng.shuffle(cars)
    rng.shuffle(smoke_zones)
    for i in range(rng.randint(1, 4)):
        kind = rng.choice(["loiter", "smoke", "night_vehicle", "restricted"])
        if kind == "loiter":
            a, b = place(rng.choice(night_windows), rng.randint(12, 20))
            actors.append(Actor(f"r{i}", "person", [people[i]], [Segment(a, b, "main_gate", "standing still")]))
            expected.append(Expected("night_loitering", ["main_gate"], a, b, earliest=a + timedelta(seconds=120)))
        elif kind == "smoke":
            w = rng.choice(all_windows)
            a, b = place(w, rng.randint(10, 15))
            z = smoke_zones.pop() if smoke_zones else "garage"
            actors.append(Actor(f"r{i}", "hazard", ["smoke"], [Segment(a, b, z, "rising from the roof")]))
            expected.append(Expected("fire_smoke", [z], a, b))
        elif kind == "night_vehicle":
            a, b = place(rng.choice(night_windows), rng.randint(10, 15))
            z = rng.choice(["parking_lot", "loading_dock", "garage"])
            actors.append(Actor(f"r{i}", "vehicle", [cars[i]], [Segment(a, b, z, "parked")]))
            expected.append(Expected("vehicle_after_hours", [z], a, b))
        else:
            w = rng.choice(all_windows)
            a, b = place(w, rng.randint(10, 15))
            actors.append(Actor(f"r{i}", "person", [people[i]], [Segment(a, b, "fuel_store", "looking at the drums")]))
            expected.append(Expected("restricted_zone", ["fuel_store"], a, b))
    return Scenario(name=f"random-{seed}", actors=actors, windows=windows, expected=expected, seed=seed)
