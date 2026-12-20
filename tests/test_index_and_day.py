"""Index queries and whole-day runs, including random scenarios (dynamic inputs)."""
import pytest

from dockwatch.agent import SecurityAgent, offline_answer
from dockwatch.evaluation import evaluate
from dockwatch.index import FrameIndex
from dockwatch.pipeline import Pipeline
from dockwatch.simulator import run
from dockwatch.world import default_scenario, random_scenario


def run_day(scenario, closed_loop=True):
    ix = FrameIndex()
    pipe = Pipeline(ix, policy_enabled=closed_loop)
    run(scenario, pipe.process, pipe.on_patrol, closed_loop=closed_loop)
    pipe.finish()
    return ix, pipe


@pytest.fixture(scope="module")
def day():
    return run_day(default_scenario(7))


def test_demo_day_catches_every_expected_alert_with_no_false_alarms(day):
    ix, _ = day
    m = evaluate(ix, default_scenario(7))
    assert m["recall"] == 1.0
    assert m["false_alarms"] == []


def test_query_by_object_show_all_truck_events(day):
    ix, _ = day
    labels = {e["label"] for e in ix.events(term="truck")}
    assert labels == {"blue Ford F150", "white Tata Ace"}


def test_query_by_time_range(day):
    ix, _ = day
    frames = ix.frames(start="2026-12-18T23:50:00", end="2026-12-19T00:10:00")
    assert frames and all("2026-12-18T23:50:00" <= f["t"] <= "2026-12-19T00:10:00" for f in frames)


def test_query_by_object_and_zone(day):
    ix, _ = day
    hits = ix.frames_with_object("person", zone="fuel_store")
    assert hits and all(h["zone"] == "fuel_store" for h in hits)


def test_free_text_search_finds_the_right_scene(day):
    ix, _ = day
    top = ix.semantic_search("smoke coming from a building", k=3)
    assert top and "smoke" in top[0]["description"]


def test_every_alert_points_at_a_real_frame(day):
    ix, _ = day
    for a in ix.alerts():
        assert ix.frame(a["frame_id"]) is not None


def test_patrol_summaries_exist_for_every_patrol(day):
    ix, _ = day
    assert len(ix.summaries("patrol")) == len(default_scenario(7).windows)


def test_offline_agent_answers_follow_up_questions(day):
    ix, _ = day
    assert "blue ford f150" in offline_answer(ix, "Show all truck events").lower()
    assert "made 2 visit" in offline_answer(ix, "How many times did the blue Ford F150 enter?")
    assert "dog" in offline_answer(ix, "What objects were in the video?")


def test_agent_tools_return_data(day):
    ix, _ = day
    ag = SecurityAgent(ix)
    assert ag.call_tool("find_object", {"object": "truck"})["events"]["count"] >= 4
    assert ag.call_tool("list_alerts", {"severity": "critical"})["count"] == 2
    assert ag.call_tool("entity_history", {"label": "F150"})["items"][0]["visits"] == 2


def test_closed_loop_is_not_slower_on_night_loitering():
    closed, _ = run_day(default_scenario(7), True)
    opened, _ = run_day(default_scenario(7), False)
    lat = lambda ix: next(r for r in evaluate(ix, default_scenario(7))["per_expected"]  # noqa: E731
                          if r["rule_id"] == "night_loitering")["latency_s"]
    assert lat(closed) <= lat(opened)


@pytest.mark.parametrize("seed", range(20))
def test_random_days_invariants(seed):
    """Dynamic inputs: random incidents at random times. Invariants must hold."""
    scn = random_scenario(seed)
    ix, _ = run_day(scn)
    m = evaluate(ix, scn)
    assert m["false_alarms"] == [], m["false_alarms"]           # never alert on normal site life
    assert m["recall_observable"] >= 0.75, m["per_expected"]    # catch what the camera actually saw
    for a in ix.alerts():                                        # every alert is traceable
        assert ix.frame(a["frame_id"]) is not None
