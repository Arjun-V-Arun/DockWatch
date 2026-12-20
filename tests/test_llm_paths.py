"""The LLM paths, tested with a fake OpenAI-style client (no network, no key)."""
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import cv2
import numpy as np

from dockwatch.agent import SecurityAgent
from dockwatch.index import FrameIndex
from dockwatch.pipeline import Pipeline
from dockwatch.perception import VLMPerception
from dockwatch.simulator import run
from dockwatch.world import default_scenario

ROOT = Path(__file__).resolve().parent.parent


class FakeCompletions:
    """First call: ask for the entity_history tool. Second call: answer from its result."""

    def __init__(self):
        self.calls = []

    def create(self, **kw):
        self.calls.append(kw)
        if len(self.calls) == 1:
            tc = NS(id="call_1", function=NS(name="entity_history", arguments=json.dumps({"label": "F150"})))
            return NS(choices=[NS(message=NS(content="", tool_calls=[tc]))])
        tool_msg = json.loads(kw["messages"][-1]["content"])
        visits = tool_msg["items"][0]["visits"]
        return NS(choices=[NS(message=NS(content=f"The blue Ford F150 entered {visits} times.", tool_calls=None))])


def test_tool_calling_loop_uses_tool_results():
    ix = FrameIndex()
    pipe = Pipeline(ix)
    run(default_scenario(7), pipe.process, pipe.on_patrol)
    pipe.finish()
    agent = SecurityAgent(ix)
    fake = FakeCompletions()
    agent.llm = NS(client=NS(chat=NS(completions=fake)), chat_model="fake", provider="fake")
    res = agent.ask("How many times did the F150 come in?")
    assert res["answer"] == "The blue Ford F150 entered 2 times."
    assert res["trace"][0]["tool"] == "entity_history"
    assert fake.calls[0]["tools"]          # tools were offered to the model


def test_llm_failure_falls_back_to_offline_answer():
    ix = FrameIndex()
    pipe = Pipeline(ix)
    run(default_scenario(7), pipe.process, pipe.on_patrol)
    pipe.finish()
    agent = SecurityAgent(ix)

    def boom(**kw):
        raise TimeoutError("quota")
    agent.llm = NS(client=NS(chat=NS(completions=NS(create=boom))), chat_model="fake", provider="fake")
    res = agent.ask("Show all truck events")
    assert res["mode"] == "offline-fallback" and "F150" in res["answer"]


def test_vlm_adapter_sends_image_and_parses_json(tmp_path):
    img = tmp_path / "f.jpg"
    cv2.imwrite(str(img), np.zeros((90, 160, 3), np.uint8))
    sent = {}

    def create(**kw):
        sent.update(kw)
        return NS(choices=[NS(message=NS(content='{"description":"A white car parked",'
                                                 '"objects":[{"kind":"vehicle","color":"white","type":"car"}]}'))])
    vlm = VLMPerception(NS(chat=NS(completions=NS(create=create))), "fake-vlm")
    out = vlm.describe_image(img)
    assert out["objects"][0]["color"] == "white"
    assert sent["messages"][0]["content"][1]["image_url"]["url"].startswith("data:image/jpeg;base64,")


def test_video_script_dry_run_with_change_filter(tmp_path):
    """A synthetic clip: 4 s static, then a box moves. The change filter should skip static frames."""
    path = tmp_path / "clip.mp4"
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 180))
    for k in range(120):
        frame = np.full((180, 320, 3), 90, np.uint8)
        x = 20 if k < 40 else 20 + (k - 40) * 3
        cv2.rectangle(frame, (x, 70), (x + 40, 110), (255, 255, 255), -1)
        vw.write(frame)
    vw.release()
    out = tmp_path / "video.db"
    r = subprocess.run([sys.executable, str(ROOT / "scripts/describe_video.py"), "--video", str(path),
                        "--out", str(out), "--dry-run", "--max-gap", "100",
                        "--work-dir", str(tmp_path / "work")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    meta = FrameIndex(out).get_meta("video")
    assert meta["sampled"] == 12 and meta["reused"] >= 3
