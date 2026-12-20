"""Add LLM-written explanations to every alert and a short brief for the day.

    python scripts/enrich.py

Rules already decided which alerts fire. This step only asks the LLM to explain
each one to a property owner, using the evidence the index holds (what was
seen, when, where, what happened before). Responses are cached on disk, so the
deployed app reads them from the database and never calls the LLM for them.
"""
from __future__ import annotations

import sys
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dockwatch.config import DATA_DIR, load_rules, zone_name  # noqa: E402
from dockwatch.index import FrameIndex  # noqa: E402
from dockwatch.llm import get_llm  # noqa: E402

SYSTEM = ("You are a security analyst writing for a property owner. Use only the evidence given. "
          "Plain English, no preamble, no bullet points.")


def explain_alerts(ix: FrameIndex, llm) -> int:
    rules = {r["id"]: r for r in load_rules()}
    n = 0
    for a in ix.alerts():
        t = datetime.fromisoformat(a["t"])
        f = ix.frame(a["frame_id"]) or {}
        before = (t - timedelta(minutes=45)).isoformat()
        history = ix.events(term=a["label"], start=before, end=a["t"]) if a["label"] else []
        tasking = ix.events(type="drone_tasking", start=before, end=(t + timedelta(minutes=5)).isoformat())
        evidence = [f"Alert: {a['message']} (rule: {rules[a['rule_id']]['description']})",
                    f"Frame {a['frame_id']} at {a['t'][11:19]} over {zone_name(a['zone'])}: \"{f.get('description', '')}\"",
                    f"Drone telemetry: battery {f.get('battery', 0):.0f}%, wind {f.get('wind')} m/s, state {f.get('drone_state')}"]
        evidence += [f"Earlier: {e['message']}" for e in history[-6:]]
        evidence += [f"Drone decision: {e['message']}" for e in tasking[-3:]]
        prompt = ("\n".join(evidence) + "\n\nIn at most two sentences, explain why this matters and what the "
                  "evidence shows. Do not repeat the recommendation, do not invent details.")
        ix.update_alert_explanation(a["id"], llm.complete(prompt, SYSTEM, max_tokens=160))
        n += 1
    return n


def day_brief(ix: FrameIndex, llm) -> str:
    sums = [s["text"] for s in ix.summaries("patrol")]
    if not sums:
        return ""
    prompt = ("Patrol summaries for one day at a logistics yard:\n- " + "\n- ".join(sums) +
              "\n\nWrite a brief for the owner in 3 sentences: what happened, what matters most, what to do first.")
    text = llm.complete(prompt, SYSTEM, max_tokens=220)
    ix.set_meta("day_brief", text)
    ix.commit()
    return text


if __name__ == "__main__":
    llm = get_llm()
    if llm is None:
        sys.exit("No GROQ_API_KEY / GEMINI_API_KEY found (set one in .env).")
    for name in ("dockwatch.db", "dockwatch_open_loop.db", "video.db"):
        p = DATA_DIR / name
        if not p.exists():
            continue
        ix = FrameIndex(p)
        n = explain_alerts(ix, llm)
        brief = day_brief(ix, llm) if name != "video.db" else ""
        print(f"{name}: explained {n} alerts. {brief[:160]}")
