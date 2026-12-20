"""DockWatch dashboard (Streamlit).

    streamlit run app.py
"""
from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import pydeck as pdk
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from dockwatch.agent import SecurityAgent  # noqa: E402
from dockwatch.config import DATA_DIR, load_property, load_rules, zone_name  # noqa: E402
from dockwatch.geo import to_latlon, zone_centroid, zone_polygons_latlon  # noqa: E402
from dockwatch.index import FrameIndex  # noqa: E402

st.set_page_config(page_title="DockWatch: Drone Security Analyst", page_icon="🛰️", layout="wide")

SEV_COLOR = {"critical": "#d7263d", "high": "#f46036", "medium": "#e0a100", "low": "#2e86ab", "info": "#5c6f82"}
SEV_ORDER = ["critical", "high", "medium", "low", "info"]

st.markdown("""
<style>
.block-container {padding-top: 1.6rem;}
.badge {display:inline-block;padding:1px 9px;border-radius:10px;color:#fff;font-size:0.78rem;font-weight:600;
        text-transform:uppercase;letter-spacing:.03em;margin-right:6px}
.card {border:1px solid rgba(128,128,128,.25);border-radius:10px;padding:10px 14px;margin-bottom:8px}
.card .t {font-weight:600}
.muted {opacity:.7;font-size:.86rem}
.chip {display:inline-block;padding:1px 8px;margin:2px 4px 2px 0;border-radius:8px;
       background:rgba(46,134,171,.15);font-size:.82rem}
.logline {font-family: ui-monospace, Menlo, Consolas, monospace; font-size:.86rem; padding:2px 0}
</style>""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Running the simulated patrol day through the agent...")
def get_index(path: str) -> FrameIndex:
    p = Path(path)
    if not p.exists():  # first run on a fresh deployment: build it (takes about a second)
        from scripts.run_sim import build
        build(closed_loop="open_loop" not in p.name, out=p)
    return FrameIndex(p)


def hhmm(t: str | None) -> str:
    return t[11:16] if t else ""


def badge(sev: str) -> str:
    return f'<span class="badge" style="background:{SEV_COLOR.get(sev, "#777")}">{sev}</span>'


def alert_card(a: dict, rules_by_id: dict) -> None:
    expl = a.get("explanation") or rules_by_id.get(a["rule_id"], {}).get("description", "")
    st.markdown(
        f'<div class="card">{badge(a["severity"])}<span class="t">{a["message"]}</span>'
        f'<div class="muted">{hhmm(a["t"])} · {zone_name(a["zone"])} · rule <code>{a["rule_id"]}</code>'
        f' · frame {a["frame_id"]}</div>'
        f'<div style="margin-top:4px">{expl}</div>'
        f'<div style="margin-top:4px"><b>Recommended:</b> {a["recommendation"]}</div></div>',
        unsafe_allow_html=True)


def site_map(frames_so_far: list[dict], current: dict | None, alert_zones: set[str], height: int = 430):
    prop = load_property()
    polys = []
    for zid, poly in zone_polygons_latlon().items():
        tags = prop["zones"][zid].get("tags", [])
        color = [215, 38, 61, 90] if zid in alert_zones else \
                [244, 96, 54, 60] if "restricted" in tags else \
                [224, 161, 0, 55] if "perimeter" in tags else [46, 134, 171, 45]
        polys.append({"zone": zone_name(zid), "polygon": poly, "fill": color})
    labels = []
    for zid in prop["zones"]:
        lat, lon = to_latlon(*zone_centroid(zid))
        labels.append({"name": zone_name(zid), "position": [lon, lat + 0.00009]})
    path = [[f["lon"], f["lat"]] for f in frames_so_far[-60:]]
    layers = [
        pdk.Layer("PolygonLayer", polys, get_polygon="polygon", get_fill_color="fill",
                  get_line_color=[90, 90, 90, 160], line_width_min_pixels=1, pickable=True),
        pdk.Layer("TextLayer", labels, get_position="position", get_text="name", get_size=13,
                  get_color=[60, 60, 60, 230]),
    ]
    if len(path) > 1:
        layers.append(pdk.Layer("PathLayer", [{"path": path}], get_path="path", get_color=[46, 134, 171, 170],
                                width_min_pixels=2))
    if current:
        layers.append(pdk.Layer("ScatterplotLayer", [{"p": [current["lon"], current["lat"]]}], get_position="p",
                                get_radius=6, get_fill_color=[215, 38, 61, 230] if current["drone_state"] == "hold"
                                else [20, 20, 20, 230], radius_min_pixels=7))
    lat0, lon0 = to_latlon(0, -5)
    deck = pdk.Deck(layers=layers, map_provider=None, map_style=None, tooltip={"text": "{zone}"},
                    initial_view_state=pdk.ViewState(latitude=lat0, longitude=lon0, zoom=17.3, pitch=0))
    st.pydeck_chart(deck, height=height)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

prop = load_property()
rules_by_id = {r["id"]: r for r in load_rules()}
video_db = DATA_DIR / "video.db"

with st.sidebar:
    st.markdown("### 🛰️ DockWatch")
    st.caption("A drone security analyst agent for one docked-drone property.")
    sources = ["Simulated patrol day"] + (["Real video clip"] if video_db.exists() else [])
    source = st.radio("Data", sources)
    mode = "closed"
    if source == "Simulated patrol day":
        mode = st.radio("Agent mode", ["closed", "open"], format_func=lambda m: {
            "closed": "Closed loop (agent re-tasks the drone)", "open": "Open loop (fixed route baseline)"}[m])
    db_path = str(video_db if source == "Real video clip" else
                  DATA_DIR / ("dockwatch.db" if mode == "closed" else "dockwatch_open_loop.db"))
    ix = get_index(db_path)
    agent = SecurityAgent(ix)
    st.divider()
    st.markdown(f"**LLM:** {'`' + agent.llm.provider + ' / ' + agent.llm.chat_model + '`' if agent.llm else 'offline (no API key): rule-based answers'}")
    st.markdown(f"**Search:** `{ix.get_meta('embedder', 'tfidf')}`")
    st.caption("Frames are simulated text descriptions plus synthetic telemetry, as the brief allows. "
               "The Real video tab shows the same pipeline on an actual aerial clip described by a VLM.")

stats = ix.stats()

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------

st.title("Drone Security Analyst Agent")
st.caption(f"{prop['name']} · {hhmm(stats['first_frame'])} {stats['first_frame'][:10] if stats['first_frame'] else ''}"
           f" to {hhmm(stats['last_frame'])} {stats['last_frame'][:10] if stats['last_frame'] else ''} · "
           f"{ix.get_meta('scenario', source)}")
sev = stats["alerts_by_severity"]
holds = len(ix.events(type="drone_tasking"))
c = st.columns(6)
c[0].metric("Frames indexed", f"{stats['frames']:,}")
c[1].metric("Objects tracked", stats["entities"])
c[2].metric("Events logged", stats["events"])
c[3].metric("Alerts", stats["alerts"])
c[4].metric("Critical / high", f"{sev.get('critical', 0)} / {sev.get('high', 0)}")
c[5].metric("Drone decisions", holds)

tab_names = ["Live Replay", "Alerts", "Event Log", "Frame Index", "Objects", "Ask the Agent", "Evaluation",
             "How It Works"]
tabs = st.tabs(tab_names)

# ---------------------------------------------------------------------------
# Live replay
# ---------------------------------------------------------------------------
with tabs[0]:
    if source == "Real video clip":
        vm = ix.get_meta("video", {})
        st.success(f"**Video summary:** {ix.get_meta('video_summary', '')}")
        sent = vm.get("vlm_calls", 0) + vm.get("cache_hits", 0)
        st.caption(f"{vm.get('file', '')} · {vm.get('sampled', 0)} frames sampled at {vm.get('sample_fps', 1)} fps · "
                   f"{sent} described by `{vm.get('vlm_model', '')}` · {vm.get('reused', 0)} skipped by the change "
                   f"filter (no new VLM call) · licence: {vm.get('licence_url') or 'see report'}")
    elif ix.get_meta("day_brief"):
        st.success(f"**Day brief:** {ix.get_meta('day_brief')}")
    patrols = ix.summaries("patrol")
    if patrols:
        labels = [f"Patrol {hhmm(p['start'])} to {hhmm(p['end'])}" for p in patrols]
        default = next((i for i, p in enumerate(patrols) if p["start"][11:13] == "23"), 0)
        pi = st.selectbox("Patrol", range(len(patrols)), index=default, format_func=lambda i: labels[i])
        window = patrols[pi]
        frames = ix.frames(window["start"], window["end"])
    else:  # real video: one continuous clip
        window = {"start": stats["first_frame"], "end": stats["last_frame"], "text": ""}
        frames = ix.frames()
    if not frames:
        st.info("No frames in this window.")
    else:
        key = f"idx_{db_path}_{window['start']}"
        st.session_state.setdefault(key, 0)
        window_alerts = ix.alerts(start=window["start"], end=window["end"])
        cc = st.columns([1, 1.4, 1, 5])
        play = cc[0].button("▶ Play", help="Replay the patrol frame by frame, as the agent saw it")
        if cc[1].button("⏭ Next alert", help="Jump to just before the next alert in this patrol"):
            cur_t = frames[st.session_state[key]]["t"]
            nxt = next((a for a in window_alerts if a["t"] > cur_t), None)
            if nxt:
                j = next(i for i, f in enumerate(frames) if f["t"] >= nxt["t"])
                st.session_state[key] = max(0, j - 8)
        if cc[2].button("⟲ Reset"):
            st.session_state[key] = 0
        idx = cc[3].slider("Frame", 0, len(frames) - 1, key=key, label_visibility="collapsed")
        left, right = st.columns([3, 2])
        map_slot, frame_slot = left.empty(), right.empty()
        alerts_slot = right.empty()
        events_slot = left.empty()
        window_events = [e for e in ix.events(start=window["start"], end=window["end"])
                         if e["type"] not in ("patrol_start", "patrol_end")]

        def render(i: int) -> None:
            f = frames[i]
            now = f["t"]
            sofar_alerts = [a for a in window_alerts if a["t"] <= now]
            recent_zone_alerts = {a["zone"] for a in sofar_alerts if (datetime.fromisoformat(now) -
                                  datetime.fromisoformat(a["t"])).total_seconds() < 300}
            with map_slot.container():
                site_map(frames[: i + 1], f, recent_zone_alerts)
            dets = ix.detections_for(f["frame_id"])
            chips = "".join(f'<span class="chip">{d["label"]}{" · " + d["entity_id"] if d["entity_id"] else ""}</span>'
                            for d in dets) or '<span class="muted">nothing detected</span>'
            state = "🔴 holding" if f["drone_state"] == "hold" and source != "Real video clip" else f["drone_state"]
            with frame_slot.container():
                if f.get("image_path") and Path(ROOT / f["image_path"]).exists():
                    st.image(str(ROOT / f["image_path"]), width="stretch")
                st.markdown(
                    f'<div class="card"><div class="t">Frame {f["frame_id"]} · {now[11:19]} · {zone_name(f["zone"])}</div>'
                    f'<div class="muted">alt {f["alt"]:.0f} m · battery {f["battery"]:.0f}% · wind {f["wind"]} m/s · '
                    f'drone {state}</div><div style="margin:6px 0">“{f["description"]}”</div>{chips}</div>',
                    unsafe_allow_html=True)
            with alerts_slot.container():
                st.markdown(f"**Alerts so far** ({len(sofar_alerts)})")
                for a in reversed(sofar_alerts[-4:]):
                    alert_card(a, rules_by_id)
            with events_slot.container():
                st.markdown("**Event log**")
                for e in [e for e in window_events if e["t"] <= now][-8:]:
                    icon = {"arrived": "➕", "moved": "↔️", "departed": "➖", "drone_tasking": "🛰️", "rtl": "🔋"}.get(e["type"], "•")
                    st.markdown(f'<div class="logline">{icon} {e["message"]}</div>', unsafe_allow_html=True)

        if play:
            for i in range(idx, len(frames)):
                render(i)
                time.sleep(0.09)
        else:
            render(idx)
        if window.get("text"):
            st.markdown("**Patrol summary**")
            st.info(window["text"])

# ---------------------------------------------------------------------------
# Alerts
# ---------------------------------------------------------------------------
with tabs[1]:
    all_alerts = ix.alerts()
    sel = st.multiselect("Severity", SEV_ORDER, default=[s for s in SEV_ORDER if sev.get(s)])
    cat = st.radio("Category", ["all", "security", "safety"], horizontal=True)
    for a in all_alerts:
        if a["severity"] in sel and (cat == "all" or a["category"] == cat):
            alert_card(a, rules_by_id)
            with st.expander(f"Frame {a['frame_id']} behind this alert"):
                f = ix.frame(a["frame_id"])
                st.write(f"**{f['t'][11:19]} · {zone_name(f['zone'])}**: {f['description']}")
                st.caption(f"Telemetry: battery {f['battery']:.0f}% · wind {f['wind']} m/s · altitude {f['alt']:.0f} m")
                dets = ix.detections_for(a["frame_id"])
                if dets:
                    st.dataframe(pd.DataFrame(dets)[["kind", "label", "entity_id", "action"]],
                                 hide_index=True, width="stretch")

# ---------------------------------------------------------------------------
# Event log
# ---------------------------------------------------------------------------
with tabs[2]:
    types = ["arrived", "moved", "departed", "drone_tasking", "rtl", "patrol_start", "patrol_end"]
    cols = st.columns([3, 2])
    chosen = cols[0].multiselect("Event types", types, default=["arrived", "departed", "drone_tasking", "rtl"])
    term = cols[1].text_input("Object filter", placeholder="truck, person, blue Ford F150, smoke...")
    evs = [e for e in ix.events(term=term or None) if e["type"] in chosen]
    st.caption(f"{len(evs)} events")
    for e in evs:
        st.markdown(f'<div class="logline">{e["t"][5:10]} {hhmm(e["t"])} · {e["message"]}</div>', unsafe_allow_html=True)
    if evs:
        st.download_button("Download CSV", pd.DataFrame(evs).to_csv(index=False), "events.csv", "text/csv")

# ---------------------------------------------------------------------------
# Frame index
# ---------------------------------------------------------------------------
with tabs[3]:
    st.markdown("Every frame is stored with its timestamp, telemetry, zone and detections. Exact queries are SQL; "
                "free-text queries rank frames by embedding similarity after SQL filters on time and zone.")
    presets = {
        "Show all truck events": {"object": "truck"},
        "People at night": {"object": "person", "start": f"{stats['first_frame'][:10]}T22:00:00"},
        "Main Gate around midnight": {"zone": "main_gate", "start": f"{stats['first_frame'][:10]}T23:45:00",
                                      "end": f"{stats['last_frame'][:10]}T00:30:00"},
        "Smoke anywhere": {"object": "smoke"},
    }
    pc = st.columns(len(presets))
    for i, (name, q) in enumerate(presets.items()):
        if pc[i].button(name, width="stretch"):
            st.session_state["fq"] = q
    q = st.session_state.get("fq", {})
    with st.form("query"):
        r1 = st.columns(4)
        obj = r1[0].text_input("Object", q.get("object", ""))
        zones = [""] + [z for z in prop["zones"] if z != "dock"]
        zone = r1[1].selectbox("Zone", zones, index=zones.index(q.get("zone", "")) if q.get("zone", "") in zones else 0,
                               format_func=lambda z: zone_name(z) if z else "any")
        start = r1[2].text_input("From (ISO time)", q.get("start", ""))
        end = r1[3].text_input("To (ISO time)", q.get("end", ""))
        text = st.text_input("Free-text search", "", placeholder="e.g. someone crouching by the fence")
        go = st.form_submit_button("Search")
    if text:
        res = ix.semantic_search(text, k=12, start=start or None, end=end or None, zone=zone or None)
        st.caption(f"Ranked by `{res[0]['method'] if res else ''}` similarity")
        df = pd.DataFrame(res)
        if not df.empty:
            st.dataframe(df[["frame_id", "t", "zone", "description", "score", "repeats"]], hide_index=True,
                         width="stretch")
    elif obj:
        res = ix.frames_with_object(obj, start or None, end or None, zone or None)
        st.caption(f"{len(res)} frames contain '{obj}'")
        evs = ix.events(term=obj, start=start or None, end=end or None, zone=zone or None)
        if evs:
            st.markdown("**Events**")
            for e in evs:
                st.markdown(f'<div class="logline">{hhmm(e["t"])} · {e["message"]}</div>', unsafe_allow_html=True)
        st.dataframe(pd.DataFrame(res), hide_index=True, width="stretch")
    else:
        res = ix.frames(start or None, end or None, zone or None, limit=500)
        st.caption(f"{len(res)} frames")
        if res:
            st.dataframe(pd.DataFrame(res)[["frame_id", "t", "zone", "description", "battery", "drone_state"]],
                         hide_index=True, width="stretch")

# ---------------------------------------------------------------------------
# Objects (entity memory)
# ---------------------------------------------------------------------------
with tabs[4]:
    st.markdown("Each object the agent has seen becomes an entity with a visit history. A new visit is only counted "
                "when the drone has seen that the object left (looked at where it was and found it gone).")
    ents = ix.entities()
    if ents:
        df = pd.DataFrame(ents)
        df["registered"] = df["whitelisted"].map({1: "yes", 0: ""})
        df["first_seen"] = df["first_seen"].str[11:16]
        df["last_seen"] = df["last_seen"].str[11:16]
        st.dataframe(df[["entity_id", "label", "kind", "visits", "first_seen", "last_seen", "registered"]],
                     hide_index=True, width="stretch")
        pick = st.selectbox("Visit history for", range(len(ents)), format_func=lambda i: f"{ents[i]['entity_id']} · {ents[i]['label']}")
        e = ents[pick]
        st.dataframe(pd.DataFrame([{"visit": v["n"], "first seen": v["start"][5:16].replace("T", " "),
                                    "last seen": v["end"][5:16].replace("T", " "),
                                    "zones": " → ".join(zone_name(z) for z in v["zones"]), "sightings": v["sightings"]}
                                   for v in e["visit_log"]]), hide_index=True, width="stretch")

# ---------------------------------------------------------------------------
# Ask the agent
# ---------------------------------------------------------------------------
with tabs[5]:
    st.markdown("Ask follow-up questions. The agent answers by calling search tools over the index, never from memory; "
                "open the trace to see which tools it used.")
    hist_key = f"chat_{db_path}"
    st.session_state.setdefault(hist_key, [])
    sugg = ["What objects were in the video?", "Show all truck events",
            "How many times did the blue Ford F150 enter?", "What happened overnight, and what should I do?"]
    sc = st.columns(len(sugg))
    clicked = None
    for i, s in enumerate(sugg):
        if sc[i].button(s, width="stretch", key=f"s{i}"):
            clicked = s
    for m in st.session_state[hist_key]:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m.get("trace"):
                with st.expander("Agent trace"):
                    st.json(m["trace"])
    question = st.chat_input("Ask about the patrol...") or clicked
    if question:
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Thinking with tools..."):
                history = [{"role": m["role"], "content": m["content"]} for m in st.session_state[hist_key][-6:]]
                res = agent.ask(question, history)
            st.markdown(res["answer"])
            st.caption(f"mode: {res['mode']}")
            if res["trace"]:
                with st.expander("Agent trace"):
                    st.json(res["trace"])
        st.session_state[hist_key] += [{"role": "user", "content": question},
                                       {"role": "assistant", "content": res["answer"], "trace": res["trace"]}]

# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
with tabs[6]:
    closed_db, open_db = DATA_DIR / "dockwatch.db", DATA_DIR / "dockwatch_open_loop.db"
    if source != "Simulated patrol day":
        st.info("Evaluation needs ground truth, so it runs on the simulated day.")
    else:
        ci, oi = get_index(str(closed_db)), get_index(str(open_db))
        cm, om = ci.get_meta("metrics"), oi.get_meta("metrics")
        st.markdown("The simulated day has **known ground truth**: nine situations a correct agent must alert on, "
                    "plus normal site life (staff, guards, a stray dog, deliveries) that must not raise anything.")
        rows = []
        for name, m, ixx in (("Closed loop (agent re-tasks drone)", cm, ci), ("Open loop (fixed route)", om, oi)):
            rows.append({"mode": name, "alerts": m["alerts_total"], "precision": f"{m['precision']:.2f}",
                         "recall": f"{m['recall']:.2f}", "recall (observable)": f"{m['recall_observable']:.2f}",
                         "false alarms": len(m["false_alarms"]), "median latency (s)": m["median_latency_s"],
                         "frames": ixx.get_meta("sim_stats", {}).get("frames")})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        per = pd.DataFrame([{"situation": c["note"] or c["rule_id"], "rule": c["rule_id"],
                             "closed loop latency (s)": c["latency_s"], "open loop latency (s)": o["latency_s"],
                             "closed alert": c["alert"]} for c, o in zip(cm["per_expected"], om["per_expected"])])
        st.dataframe(per, hide_index=True, width="stretch")
        st.bar_chart(per.set_index("situation")[["closed loop latency (s)", "open loop latency (s)"]], stack=False)
        st.markdown("**Reading this:** Holding the drone over a night intruder turns a single sighting into a measured "
                    "dwell, so the loitering alert fires sooner. Holding is not free: while the drone watches one "
                    "target it is not patrolling elsewhere, which can delay a second incident (see the fuel store at "
                    "03:00, when the drone was holding over the black sedan).")
        sweep = DATA_DIR / "sweep.json"
        if sweep.exists():
            sw = json.loads(sweep.read_text())
            st.markdown(f"**Random-day sweep:** {sw['days']} generated days with {sw['expected']} random incidents: "
                        f"{sw['detected_observable']} of {sw['observable']} observable incidents detected, "
                        f"{sw['false_alarms']} false alarms.")

# ---------------------------------------------------------------------------
# How it works
# ---------------------------------------------------------------------------
with tabs[7]:
    st.graphviz_chart("""
digraph G { rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#eef3f8", fontname=Helvetica, fontsize=11];
 tel [label="Telemetry\\n(5 s)"]; frm [label="Video frames\\n(15 s)"];
 align [label="Time alignment\\n+ geofence zone"]; per [label="Perception\\ntext parser | VLM\\n(same JSON)"];
 mem [label="Entity memory\\nvisits via absence evidence"]; rules [label="Rule engine\\n(YAML, cooldowns)"];
 pol [label="Patrol policy\\nhold / release / RTL"]; idx [label="Frame index\\nSQLite + embeddings"];
 ag [label="Tool-calling agent\\n(Q&A, summaries)"]; ui [label="Dashboard"];
 tel -> align; frm -> per; align -> per; per -> mem; mem -> rules; mem -> pol; rules -> idx; mem -> idx; per -> idx;
 pol -> tel [label=" commands", style=dashed]; idx -> ag; idx -> ui; ag -> ui; }""")
    st.markdown("""
- **Rules decide, the LLM explains.** Alerts come from deterministic YAML rules so they are testable and cannot be hallucinated. The LLM writes explanations and answers questions using tools over the index.
- **One perception format.** Simulated text frames and real images (via a VLM) produce the same structured record, so tests run on deterministic text and the demo runs on real video.
- **Identity across the day.** Objects become entities. A return visit is only counted with evidence the object left, so a car parked all day is one visit.
- **Closed loop.** The agent can hold the drone over a night intruder or smoke, and orders a return to dock on low battery.
- **Scale path.** A queue between ingest and perception, frame-difference sampling before any model call, a cheap detector before the VLM, per-property partitions, and a vector database behind the same search interface.
""")
