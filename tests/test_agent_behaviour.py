"""Behaviour tests in the brief's spirit: "truck logged correctly", "alert raised at midnight"."""
from conftest import Feed


def test_truck_logged_correctly(feed):
    feed.frame("12:00", "garage", "a blue Ford F150 pickup truck parked")
    ev = feed.events[0]
    assert ev.type == "arrived"
    assert ev.message == "Blue Ford F150 spotted at Garage, 12:00."


def test_alert_raised_for_loitering_at_midnight(feed):
    for t in ["23:59:00", "23:59:30", "00:00:00", "00:00:30", "00:01:15"]:
        feed.frame(t, "main_gate", "a person in a dark hoodie standing near the gate", day=18 if t > "12" else 19)
    assert "night_loitering" in feed.rules_fired()
    a = next(a for a in feed.alerts if a.rule_id == "night_loitering")
    assert a.severity == "critical"
    assert a.message.startswith("Person loitering at Main Gate, 00:01")


def test_same_person_at_noon_raises_nothing(feed):
    for t in ["11:59", "12:00", "12:01", "12:02", "12:03"]:
        feed.frame(t, "main_gate", "a person in a dark hoodie standing near the gate")
    assert feed.alerts == []


def test_dwell_boundary_119s_vs_121s():
    short, long_ = Feed(), Feed()
    short.frame("23:00:00", "main_gate", "a person in a red jacket standing")
    short.frame("23:01:59", "main_gate", "a person in a red jacket standing")
    long_.frame("23:00:00", "main_gate", "a person in a red jacket standing")
    long_.frame("23:02:01", "main_gate", "a person in a red jacket standing")
    assert "night_loitering" not in short.rules_fired()
    assert "night_loitering" in long_.rules_fired()


def test_guard_at_night_is_not_an_intruder(feed):
    for t in ["00:10", "00:12", "00:14"]:
        feed.frame(t, "north_fence", "a security guard in uniform checking the fence", day=19)
    assert feed.alerts == []


def test_dog_at_night_is_not_an_alert(feed):
    for t in ["00:10", "00:12", "00:14"]:
        feed.frame(t, "north_fence", "a stray dog trotting along the fence", day=19)
    assert feed.alerts == []


def test_one_alert_per_loitering_episode_not_per_frame(feed):
    for i in range(20):   # 10 minutes of the same person
        feed.frame(f"23:{10 + i // 2:02d}:{(i % 2) * 30:02d}", "main_gate", "a person in a red jacket standing")
    assert feed.rules_fired().count("night_loitering") == 1


def test_same_truck_twice_is_one_entity_two_visits(feed):
    feed.frame("09:10", "parking_lot", "a blue Ford F150 pickup truck parked")
    for t in ["09:40", "09:40:15", "09:40:30"]:          # drone looks again: gone
        feed.frame(t, "parking_lot", "No activity in the parking lot")
    feed.frame("12:20", "garage", "a blue Ford F-150 pickup parked")
    trucks = [e for e in feed.pipe.memory.entities.values() if e.label == "blue Ford F150"]
    assert len(trucks) == 1 and len(trucks[0].visits) == 2
    assert "repeat_unknown_vehicle" in feed.rules_fired()


def test_parked_all_day_is_one_visit_not_two(feed):
    feed.frame("09:10", "parking_lot", "a blue Ford F150 pickup truck parked")
    feed.frame("12:20", "parking_lot", "a blue Ford F150 pickup truck parked")   # no evidence it ever left
    truck = next(e for e in feed.pipe.memory.entities.values() if e.label == "blue Ford F150")
    assert len(truck.visits) == 1
    assert "repeat_unknown_vehicle" not in feed.rules_fired()


def test_registered_vehicle_at_night_is_fine_unknown_is_not(feed):
    feed.frame("02:00", "parking_lot", "a white Toyota Hiace van parked", day=19)
    assert feed.alerts == []
    feed.frame("02:01", "loading_dock", "a black sedan idling with headlights off", day=19)
    assert feed.rules_fired() == ["vehicle_after_hours"]


def test_worker_in_fuel_store_ok_stranger_not(feed):
    feed.frame("12:40", "fuel_store", "a worker in a hi-vis vest refuelling a jerry can")
    assert feed.alerts == []
    feed.frame("12:41", "fuel_store", "a man in a brown cap looking at the drums")
    assert feed.rules_fired() == ["restricted_zone"]


def test_emergency_smoke_is_critical_at_any_hour(feed):
    feed.frame("14:00", "garage", "thick grey smoke rising from the garage roof")
    assert feed.alerts[0].rule_id == "fire_smoke" and feed.alerts[0].severity == "critical"


def test_low_battery_raises_safety_alert_and_returns_to_dock():
    f = Feed(policy=True)
    cmds = f.frame("03:29", "garage", "No movement around the garage", day=19, battery=19.4)
    assert "low_battery" in f.rules_fired()
    assert cmds and cmds[0][0] == "rtl"


def test_high_wind_safety_alert(feed):
    feed.frame("17:00", "office", "No activity around the office", wind=13.5)
    assert feed.rules_fired() == ["high_wind"]


def test_agent_holds_drone_over_night_intruder():
    f = Feed(policy=True)
    cmds = f.frame("00:01", "main_gate", "a person in a dark hoodie standing", day=19)
    assert cmds[0][0] == "hold"
    assert any(e.type == "drone_tasking" for e in f.events)


def test_no_hold_when_battery_is_low():
    f = Feed(policy=True)
    cmds = f.frame("00:01", "main_gate", "a person in a dark hoodie standing", day=19, battery=25)
    assert cmds == []


def test_out_of_order_telemetry_is_aligned_by_time(feed):
    from datetime import datetime
    from conftest import tele_at
    from dockwatch.models import RawFrame
    late = tele_at("garage", datetime(2026, 12, 18, 12, 0, 10))
    early = tele_at("main_gate", datetime(2026, 12, 18, 12, 0, 0))
    feed.pipe.ingest_telemetry([late, early])           # arrives newest first
    feed.pipe.process(RawFrame(0, datetime(2026, 12, 18, 12, 0, 5), "sim", text="a blue truck parked"))
    assert feed.pipe.index.frames()[0]["zone"] == "main_gate"   # uses the 12:00:00 sample, not 12:00:10


def test_second_intruder_during_a_hold_gets_its_own_watch_time():
    """Regression: found by the random sweep (seed 1033). A second person arrived while the
    drone was already holding for the first; the hold ended before the second had dwelt 2 min."""
    f = Feed(policy=True)
    t0 = __import__("datetime").datetime(2026, 12, 18, 23, 59)
    for k in range(30):  # 7.5 minutes of frames, 15 s apart
        t = t0 + __import__("datetime").timedelta(seconds=15 * k)
        text = "a person in an orange vest standing still"
        if k >= 16:                                   # second person from 00:03
            text += "; a man in a brown cap standing still"
        f.frame(t.strftime("%H:%M:%S"), "main_gate", text, day=t.day)
    assert any("extending hold" in e.message for e in f.events)
    loiterers = {a.label for a in f.alerts if a.rule_id == "night_loitering"}
    assert loiterers == {"person in orange vest", "person in brown cap"}
