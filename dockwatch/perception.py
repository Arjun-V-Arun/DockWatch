"""Perception: turn a frame into structured detections.

Two adapters, one output format:

* TextPerception reads a simulated text frame ("a blue Ford F150 pickup truck
  parked; a stray dog sniffing around") with a small rule-based parser.
* VLMPerception sends a real image to a vision-language model and asks for
  JSON in the same schema.

Both go through the same normalisers (`make_vehicle`, `make_person`, ...), so
everything downstream (memory, rules, index) never knows which one ran. That
is what lets the tests use deterministic text frames while the demo uses video.
"""
from __future__ import annotations

import base64
import json
import re
from pathlib import Path

from .models import Detection

COLORS = ["blue", "red", "white", "black", "grey", "gray", "silver", "yellow", "green", "brown",
          "orange", "dark", "maroon"]
MAKES = [  # (pattern, canonical make, vehicle type)
    (r"ford\s*f-?150", "Ford F150", "pickup"),
    (r"toyota\s*hiace", "Toyota Hiace", "van"),
    (r"honda\s*city", "Honda City", "car"),
    (r"tata\s*ace", "Tata Ace", "truck"),
    (r"mahindra\s*bolero", "Mahindra Bolero", "suv"),
]
VEHICLE_TYPES = [  # longest phrases first
    ("box truck", "truck"), ("mini truck", "truck"), ("pickup truck", "pickup"), ("pickup", "pickup"),
    ("truck", "truck"), ("lorry", "truck"), ("sedan", "car"), ("hatchback", "car"), ("car", "car"),
    ("van", "van"), ("suv", "suv"), ("motorcycle", "motorcycle"), ("motorbike", "motorcycle"),
    ("scooter", "motorcycle"), ("bus", "bus"), ("forklift", "forklift"),
]
VEHICLE_CATEGORY = {"pickup": "truck", "truck": "truck", "car": "car", "suv": "car", "van": "van",
                    "motorcycle": "motorcycle", "bus": "bus", "forklift": "forklift"}
PERSON_WORDS = ["person", "man", "woman", "guard", "worker", "individual", "pedestrian", "figure",
                "intruder", "people", "officer"]
CLOTHING = ["hoodie", "jacket", "hi-vis vest", "vest", "uniform", "raincoat", "cap", "helmet", "shirt", "coat"]
ANIMALS = ["dog", "cat", "cow", "goat", "monkey", "bird"]
HAZARDS = [("flames", "fire"), ("fire", "fire"), ("smoke", "smoke")]
ACTIONS = ["entering", "leaving", "exiting", "parked", "idling", "standing", "walking", "running",
           "loitering", "climbing", "crouching", "unloading", "loading", "stacking", "looking around",
           "pacing", "driving", "crossing", "sniffing", "trotting", "rising", "spreading", "moving",
           "refuelling", "checking", "doing rounds", "looking", "unloaded", "trotting"]
EMPTY_WORDS = ["no activity", "no movement", "empty", "quiet", "all clear", "nothing", "no one"]


def _has(text: str, word: str) -> bool:
    return re.search(rf"\b{re.escape(word)}\b", text) is not None


def _first(text: str, words: list[str]) -> str | None:
    hits = [(m.start(), w) for w in words for m in [re.search(rf"\b{re.escape(w)}\b", text)] if m]
    return min(hits)[1] if hits else None


def _color(text: str) -> str | None:
    c = _first(text, COLORS)
    return "grey" if c == "gray" else c


def _action(text: str) -> str | None:
    return _first(text, ACTIONS)


# ---------------------------------------------------------------------------
# Normalisers shared by both adapters
# ---------------------------------------------------------------------------

def make_vehicle(color: str | None, make: str | None, vtype: str | None, text: str = "",
                 action: str | None = None, plate: str | None = None, extra: dict | None = None,
                 noun: str | None = None) -> Detection:
    vtype = vtype or "vehicle"
    noun = make or noun or vtype
    label = f"{color} {noun}" if color else noun
    attrs = {"color": color, "make": make, "vtype": vtype, "category": VEHICLE_CATEGORY.get(vtype, vtype)}
    if plate:
        attrs["plate"] = plate
    attrs.update(extra or {})
    return Detection("vehicle", label, attrs, action, text)


def make_person(role: str | None, clothing: str | None, text: str = "", action: str | None = None) -> Detection:
    if role == "guard":
        label = "security guard"
    elif role == "worker" and clothing:
        label = f"worker in {clothing}"
    elif clothing:
        label = f"person in {clothing}"
    else:
        label = role or "person"
    return Detection("person", label, {"role": role, "clothing": clothing}, action, text)


def make_simple(kind: str, label: str, text: str = "", action: str | None = None, **attrs) -> Detection:
    return Detection(kind, label, attrs, action, text)


# ---------------------------------------------------------------------------
# Text adapter
# ---------------------------------------------------------------------------

def parse_clause(clause: str) -> Detection | None:
    """One clause -> one detection. Order matters: a hazard outranks anything,
    a vehicle or person outranks the gate it is passing through."""
    raw = clause.strip()
    t = raw.lower()
    if not t:
        return None
    action = _action(t)

    for word, label in HAZARDS:
        if _has(t, word):
            return make_simple("hazard", label, raw, action, color=_color(t))

    make = vtype = None
    for pat, canon, mtype in MAKES:
        if re.search(pat, t):
            make, vtype = canon, mtype
            break
    noun = None
    for phrase, kind in VEHICLE_TYPES:
        if _has(t, phrase):
            vtype, noun = vtype or kind, phrase
            break
    if make or vtype:
        plate = re.search(r"plate\s+([A-Z0-9-]{4,})", raw, re.I)
        extra = {}
        if "engine running" in t or "idling" in t:
            extra["engine_running"] = True
        if "lights off" in t or "headlights off" in t:
            extra["lights_off"] = True
        return make_vehicle(_color(t), make, vtype, raw, action, plate.group(1).upper() if plate else None, extra,
                            noun=noun)

    if any(_has(t, w) for w in PERSON_WORDS):
        role = "guard" if ("guard" in t or "security" in t) else "worker" if ("worker" in t or "hi-vis" in t) else None
        clothing = None
        cloth = _first(t, CLOTHING)
        if cloth:
            m = re.search(rf"(\w+)\s+{re.escape(cloth)}", t)
            adj = m.group(1) if m and m.group(1) in COLORS + ["hi-vis"] else None
            clothing = f"{'grey' if adj == 'gray' else adj} {cloth}" if adj and adj != cloth.split()[0] else cloth
        return make_person(role, clothing, raw, action)

    animal = _first(t, ANIMALS)
    if animal:
        return make_simple("animal", animal, raw, action)

    if _has(t, "gate") and ("open" in t or "ajar" in t):
        return make_simple("gate", "gate open", raw, action, state="open")

    if any(w in t for w in EMPTY_WORDS):
        return None  # an explicit "nothing here"
    return make_simple("unknown", raw[:60], raw, action)


def parse_text_frame(text: str) -> list[Detection]:
    """Split a text frame into clauses and parse each one."""
    body = text.split("|")[-1] if "|" in text else text   # tolerate "Frame 12 | time | text"
    clauses = [c for part in body.split(";") for c in re.split(r"(?<=[.!?])\s+", part)]
    out = [d for d in (parse_clause(c) for c in clauses) if d]
    return out


class TextPerception:
    name = "text-parser"

    def perceive(self, text: str) -> list[Detection]:
        return parse_text_frame(text)


# ---------------------------------------------------------------------------
# VLM adapter (real images)
# ---------------------------------------------------------------------------

VLM_PROMPT = """You are the camera analyst on a security drone looking down at a property.
Describe this frame for a security log. Reply with JSON only, in exactly this shape:
{"description": "<one sentence, plain English, what is visible>",
 "objects": [{"kind": "vehicle|person|animal|hazard|gate|other",
              "color": "<main colour or null>", "make": "<make and model if readable or null>",
              "type": "<car|pickup|truck|van|suv|motorcycle|bus or null>",
              "role": "<guard|worker or null>", "clothing": "<e.g. dark hoodie or null>",
              "action": "<parked|walking|standing|entering|leaving|... or null>",
              "count": <integer, how many identical ones>}]}
Only list things you can actually see. Use kind "hazard" only for smoke or fire."""


def detections_from_vlm(payload: dict) -> list[Detection]:
    """Normalise a VLM JSON reply into Detections (same shape as the text adapter)."""
    out: list[Detection] = []
    for o in payload.get("objects", []) or []:
        kind = (o.get("kind") or "other").lower()
        n = max(1, min(int(o.get("count") or 1), 12))
        for _ in range(n):
            if kind == "vehicle":
                make_raw = o.get("make")
                make = None
                if make_raw:
                    for pat, canon, mtype in MAKES:
                        if re.search(pat, make_raw.lower()):
                            make = canon
                            break
                    make = make or make_raw
                vt = (o.get("type") or "").lower() or None
                vt = dict(VEHICLE_TYPES).get(vt, vt)
                color = (o.get("color") or "").lower() or None
                out.append(make_vehicle("grey" if color == "gray" else color, make, vt, json.dumps(o), o.get("action")))
            elif kind == "person":
                out.append(make_person(o.get("role"), o.get("clothing"), json.dumps(o), o.get("action")))
            elif kind == "hazard":
                label = "fire" if "fire" in json.dumps(o).lower() else "smoke"
                out.append(make_simple("hazard", label, json.dumps(o), o.get("action")))
            elif kind == "animal":
                out.append(make_simple("animal", o.get("type") or "animal", json.dumps(o), o.get("action")))
            elif kind == "gate":
                out.append(make_simple("gate", "gate open" if "open" in json.dumps(o).lower() else "gate", json.dumps(o)))
    return out


def parse_json_reply(text: str) -> dict:
    """VLMs sometimes wrap JSON in ``` fences, add a sentence, or (reasoning models such as
    Qwen3) put their thinking in <think> tags first; strip that and pull out the object."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    text = text.split("</think>")[-1]
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return {"description": text.strip()[:200], "objects": []}
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return {"description": text.strip()[:200], "objects": []}


class VLMPerception:
    """Calls a vision model through an OpenAI-compatible API (Groq or Gemini)."""
    name = "vlm"

    def __init__(self, client, model: str):
        self.client, self.model = client, model

    def describe_image(self, image_path: str | Path) -> dict:
        b64 = base64.b64encode(Path(image_path).read_bytes()).decode()
        resp = self.client.chat.completions.create(
            model=self.model,
            temperature=0.1,
            messages=[{"role": "user", "content": [
                {"type": "text", "text": VLM_PROMPT},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
            ]}],
        )
        return parse_json_reply(resp.choices[0].message.content or "")
