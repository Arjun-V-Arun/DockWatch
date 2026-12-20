# DockWatch: Drone Security Analyst Agent

A prototype agent that watches one property through a docked patrol drone. It reads telemetry and video frames as they arrive, recognises vehicles, people, hazards and the gate, remembers them across the day, raises security and safety alerts from declarative rules, re-tasks the drone when something needs a closer look, and indexes every frame so you can query by time, object, zone or free text. A Streamlit dashboard shows the replay, alerts, event log, frame index, object memory, a tool-calling Q&A agent and an evaluation against ground truth.

## Quick Start (Windows, PowerShell)

```powershell
cd C:\Users\arjun\Projects\dockwatch
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt -r requirements-dev.txt

python -m pytest -q                 # 62 tests, no API key or network needed
python scripts\evaluate.py          # builds both databases (closed and open loop) + 60-day random sweep
streamlit run app.py                # dashboard at http://localhost:8501
```

The app works with no API key: Q&A falls back to a rule-based router. Add a key for the LLM features:

```powershell
copy .env.example .env              # then put your GROQ_API_KEY (or GEMINI_API_KEY) in .env
python scripts\list_models.py       # see which models your key can use; set LLM_MODEL / VLM_MODEL if needed
```

## The Real Clip

```powershell
python scripts\describe_video.py --video C:\path\to\clip.mp4 --zone parking_lot --licence-url https://www.pexels.com/video/...
python scripts\enrich.py            # LLM explanations for every alert + a day brief (cached)
```

`describe_video.py` samples the clip at 1 frame per second, sends only frames that changed (or are 10 s old) to the VLM, caches every reply by image hash, and runs the frames through the same pipeline into `data/video.db`. Tune `--diff` if too many or too few frames go to the VLM; use `--dry-run` to test without a key.

## Deploy (Streamlit Community Cloud)

1. Commit everything, including `data/*.db`, `data/sweep.json`, `data/video/frames/` and `data/video/cache/`, so the deployed app never needs to call the VLM. Do **not** commit `.env` (it is in `.gitignore`).
2. Push to GitHub, open share.streamlit.io, **Create app**, pick the repo, branch and `app.py`.
3. Advanced settings: Python 3.12. Secrets: `GROQ_API_KEY = "..."` (and `LLM_MODEL = "..."` if you changed it).
4. Open the link in an incognito window and click through every tab. Idle apps sleep; open it yourself shortly before submitting.

## Layout

```
config/property.yaml     zones (geofences), registered vehicles, patrol settings
config/rules.yaml        alert rules (declarative; rules decide, the LLM explains)
dockwatch/world.py       the simulated property: actors, incidents, ground truth
dockwatch/simulator.py   closed-loop patrol: frames every 15 s, telemetry every 5 s, accepts hold/release/rtl
dockwatch/perception.py  text parser and VLM adapter, both producing the same detections
dockwatch/memory.py      entity memory and visit counting by absence evidence
dockwatch/rules.py       rule engine with per-visit cooldowns
dockwatch/policy.py      patrol policy: hold over night intruders or smoke, return to dock on low battery
dockwatch/pipeline.py    the per-frame loop and patrol summaries
dockwatch/index.py       SQLite frame index, exact queries, embedding search
dockwatch/agent.py       tool-calling Q&A agent with an offline fallback
dockwatch/evaluation.py  precision, recall, observable recall, latency against ground truth
scripts/                 run_sim, evaluate, describe_video, enrich, list_models
app.py                   Streamlit dashboard
tests/                   62 tests, including 20 random days and mocked LLM paths
```
