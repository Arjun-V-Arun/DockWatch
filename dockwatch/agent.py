"""The question-answering agent.

An LLM with tools: it never sees the raw database. It decides which of these
functions to call, reads what they return, and answers from that alone:

    find_object      frames and events for an object ("truck", "blue Ford F150")
    list_events      the event log, filtered by type, time, zone or object
    list_alerts      alerts, filtered by severity or time
    entity_history   one vehicle or person: every visit, with times and zones
    search_frames    semantic search over frame descriptions
    overview         counts, objects seen and the per-patrol summaries

The loop is written by hand (about 60 lines) rather than with a framework, so
every step is visible: the dashboard shows the tool calls as a trace.

Without an API key, `offline_answer` handles the common questions with simple
pattern matching, so the deployed demo never goes blank.
"""
from __future__ import annotations

import json
import re
from typing import Any

from .config import load_property, zone_name
from .index import FrameIndex
from .llm import get_llm

ZONES = [z for z in load_property()["zones"] if z != "dock"]

TOOLS = [
    {"type": "function", "function": {
        "name": "find_object",
        "description": "Frames and events that contain an object type or label, e.g. 'truck', 'person', "
                       "'blue Ford F150', 'smoke', 'dog'. Use for 'show all X events' and 'when was X seen'.",
        "parameters": {"type": "object", "properties": {
            "object": {"type": "string"},
            "start": {"type": "string", "description": "ISO datetime, optional"},
            "end": {"type": "string", "description": "ISO datetime, optional"},
            "zone": {"type": "string", "enum": ZONES}}, "required": ["object"]}}},
    {"type": "function", "function": {
        "name": "list_events",
        "description": "The event log: arrivals, moves, departures, drone decisions, patrol starts and ends.",
        "parameters": {"type": "object", "properties": {
            "type": {"type": "string", "enum": ["arrived", "moved", "departed", "drone_tasking", "rtl",
                                                "patrol_start", "patrol_end"]},
            "object": {"type": "string"}, "start": {"type": "string"}, "end": {"type": "string"},
            "zone": {"type": "string", "enum": ZONES}}}}},
    {"type": "function", "function": {
        "name": "list_alerts",
        "description": "Security and safety alerts with their recommendations.",
        "parameters": {"type": "object", "properties": {
            "severity": {"type": "string", "enum": ["critical", "high", "medium", "low", "info"]},
            "start": {"type": "string"}, "end": {"type": "string"}}}}},
    {"type": "function", "function": {
        "name": "entity_history",
        "description": "Everything about one vehicle or person: visits, times, zones. E.g. 'blue Ford F150'.",
        "parameters": {"type": "object", "properties": {"label": {"type": "string"}}, "required": ["label"]}}},
    {"type": "function", "function": {
        "name": "search_frames",
        "description": "Semantic search over frame descriptions, for fuzzy questions like 'anyone acting "
                       "suspiciously near the fence'. Optional time and zone filters.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string"}, "start": {"type": "string"}, "end": {"type": "string"},
            "zone": {"type": "string", "enum": ZONES}, "k": {"type": "integer"}}, "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "overview",
        "description": "Counts, every object type seen, and a summary of each patrol. Start here for broad questions.",
        "parameters": {"type": "object", "properties": {}}}},
]


def _clip(rows: list[dict], keys: list[str], n: int = 40) -> dict:
    return {"count": len(rows), "items": [{k: r.get(k) for k in keys} for r in rows[:n]],
            "truncated": len(rows) > n}


class SecurityAgent:
    def __init__(self, index: FrameIndex):
        self.index = index
        self.llm = get_llm()

    # ---------------- tools ----------------
    def call_tool(self, name: str, args: dict) -> Any:
        ix = self.index
        if name == "find_object":
            frames = ix.frames_with_object(args["object"], args.get("start"), args.get("end"), args.get("zone"))
            events = ix.events(term=args["object"], start=args.get("start"), end=args.get("end"), zone=args.get("zone"))
            return {"frames": _clip(frames, ["frame_id", "t", "zone", "objects"], 25),
                    "events": _clip(events, ["t", "type", "zone", "message"], 40)}
        if name == "list_events":
            rows = ix.events(args.get("type"), args.get("object"), args.get("start"), args.get("end"), args.get("zone"))
            return _clip(rows, ["t", "type", "zone", "message", "frame_id"], 60)
        if name == "list_alerts":
            rows = ix.alerts(args.get("severity"), args.get("start"), args.get("end"))
            return _clip(rows, ["t", "severity", "zone", "message", "recommendation", "explanation", "frame_id"], 40)
        if name == "entity_history":
            rows = ix.entities(term=args["label"])
            return _clip(rows, ["entity_id", "label", "kind", "visits", "whitelisted", "first_seen", "last_seen",
                                "visit_log"], 10)
        if name == "search_frames":
            rows = ix.semantic_search(args["query"], int(args.get("k") or 8), args.get("start"), args.get("end"),
                                      args.get("zone"))
            return _clip(rows, ["frame_id", "t", "zone", "description", "score", "repeats"], 12)
        if name == "overview":
            st = ix.stats()
            return {"stats": {k: v for k, v in st.items() if k != "objects"},
                    "objects_seen": st["objects"][:30],
                    "patrol_summaries": [s["text"] for s in ix.summaries("patrol")],
                    "zones": {z: zone_name(z) for z in ZONES}}
        return {"error": f"unknown tool {name}"}

    def system_prompt(self) -> str:
        st = self.index.stats()
        prop = load_property()
        return (
            f"You are the security analyst agent for {prop['name']}, watched by a docked patrol drone. "
            f"The monitored period runs from {st['first_frame']} to {st['last_frame']} (local time). "
            f"Zones: {', '.join(f'{z} = {zone_name(z)}' for z in ZONES)}. "
            "Answer only from tool results; never invent sightings. Quote times as HH:MM and mention frame ids "
            "when useful. Be concise: a direct answer first, then the supporting list. When something needs "
            "action, end with one practical recommendation. If the data cannot answer, say so."
        )

    # ---------------- the loop ----------------
    def ask(self, question: str, history: list[dict] | None = None, max_steps: int = 6) -> dict:
        if self.llm is None:
            return {"answer": offline_answer(self.index, question), "trace": [], "mode": "offline"}
        messages = [{"role": "system", "content": self.system_prompt()}] + (history or []) + \
                   [{"role": "user", "content": question}]
        trace = []
        try:
            for _ in range(max_steps):
                resp = self.llm.client.chat.completions.create(
                    model=self.llm.chat_model, messages=messages, tools=TOOLS, tool_choice="auto", temperature=0.1,
                    **(self.llm.reasoning_args() if hasattr(self.llm, "reasoning_args") else {}))
                msg = resp.choices[0].message
                if not msg.tool_calls:
                    return {"answer": msg.content or "", "trace": trace, "mode": self.llm.provider}
                messages.append({"role": "assistant", "content": msg.content or "", "tool_calls": [
                    {"id": tc.id, "type": "function",
                     "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                    for tc in msg.tool_calls]})
                for tc in msg.tool_calls:
                    try:
                        args = json.loads(tc.function.arguments or "{}")
                    except json.JSONDecodeError:
                        args = {}
                    result = self.call_tool(tc.function.name, args)
                    trace.append({"tool": tc.function.name, "args": args,
                                  "result_count": result.get("count") if isinstance(result, dict) else None})
                    messages.append({"role": "tool", "tool_call_id": tc.id,
                                     "content": json.dumps(result, default=str)[:12000]})
            return {"answer": "I ran out of steps; try a narrower question.", "trace": trace, "mode": self.llm.provider}
        except Exception as ex:  # noqa: BLE001 - quota, network, model removed...
            return {"answer": offline_answer(self.index, question) +
                    f"\n\n_(LLM unavailable: {type(ex).__name__}. Answered offline.)_",
                    "trace": trace, "mode": "offline-fallback"}


# ---------------------------------------------------------------------------
# Offline router: no LLM, pattern matching over the same tools
# ---------------------------------------------------------------------------

def _hhmm(t: str) -> str:
    return t[11:16] if t and len(t) >= 16 else str(t)


def offline_answer(index: FrameIndex, question: str) -> str:
    q = question.lower().strip()
    m = re.search(r"(?:show|list|find|give)\s+(?:me\s+)?(?:all\s+)?(?:the\s+)?([\w\s-]+?)\s+(?:events|frames|sightings|activity)", q)
    if m:
        term = m.group(1).strip()
        events = index.events(term=term)
        frames = index.frames_with_object(term)
        if not events and not frames:
            return f"No {term} events in the record."
        lines = [f"**{len(events)} {term} events** across {len(frames)} frames:"]
        lines += [f"- {_hhmm(e['t'])}: {e['message']}" for e in events[:30]]
        return "\n".join(lines)
    if re.search(r"what (objects|things)|which objects|objects (were )?in", q):
        st = index.stats()
        lines = ["Objects seen (frames each appeared in):"]
        lines += [f"- {o['label']} ({o['kind']}): {o['frames']} frames" for o in st["objects"]]
        return "\n".join(lines)
    if "alert" in q:
        al = index.alerts()
        return "\n".join([f"**{len(al)} alerts:**"] + [f"- {_hhmm(a['t'])} [{a['severity']}] {a['message']}"
                                                     for a in al])
    if re.search(r"how many times|how often|visit|enter", q):
        for e in index.entities():
            if e["label"].lower() in q or (e.get("vtype") and e["vtype"] in q and e["kind"] == "vehicle"):
                visits = "; ".join(f"visit {v['n']}: {_hhmm(v['start'])} to {_hhmm(v['end'])}" for v in e["visit_log"])
                return f"{e['label']} made {e['visits']} visit(s): {visits}."
    if "summar" in q or "what happened" in q:
        return "\n\n".join(s["text"] for s in index.summaries("patrol"))
    hits = index.semantic_search(question, k=6)
    if not hits:
        return "Nothing in the record matches that."
    return "\n".join(["Closest matching frames:"] + [f"- {_hhmm(h['t'])} {zone_name(h['zone'])}: {h['description']}"
                                                     for h in hits])
