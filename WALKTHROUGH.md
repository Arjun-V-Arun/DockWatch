# Walkthrough: How DockWatch Works

Read this before recording the video. Every section points to the file that does the work.

## One Frame, End to End

Take frame 1084 of the demo day: 00:01:00, the drone is over the Main Gate.

1. **Telemetry arrives** (`simulator.py`): Three samples, 5 s apart, with latitude, longitude, altitude, heading, battery and wind. The pipeline keeps telemetry sorted by time, even if samples arrive out of order, and picks the latest sample at or before the frame's timestamp (`Pipeline.telemetry_at`).
2. **Where is the drone?** (`geo.py`): The latitude and longitude are converted to local metres and tested against each zone polygon (ray casting). Result: `main_gate`. The camera does not know where it is; telemetry does.
3. **What does it see?** (`perception.py`): The text frame is "a person in a dark hoodie standing near the gate, looking around". The parser splits clauses and matches vocabularies in priority order (hazard, vehicle, person, animal, gate). Result: one detection, kind `person`, label `person in dark hoodie`, action `standing`. A real image goes to the VLM instead, which answers in the same JSON schema and passes through the same normalisers.
4. **Have we seen it before?** (`memory.py`): The signature `person:person in dark hoodie` matches entity P3, first seen at 23:59 at the same gate. Its dwell in this zone is now 2 minutes.
5. **Should we alert?** (`rules.py`): Rule `night_loitering` asks for a person, in a perimeter zone, between 22:00 and 06:00, dwelling at least 120 s, who is not a guard. All true, and there is no cooldown for P3 on this visit, so an alert fires: "Person loitering at Main Gate, 00:01 (2 min so far)." with its recommendation.
6. **What should the drone do?** (`policy.py`): Already holding over the gate since 23:59 (night, non-guard person, battery above 30%), so it keeps holding, up to 5 minutes. If a new target appears during a hold, the timer restarts for it (overall cap 10 minutes). Without the hold, the drone would have left after 60 s and only come back about 6 minutes later.
7. **Store it** (`index.py`): The frame, its telemetry, the detection (with entity id P3), the event and the alert go into SQLite.
8. **Later questions** (`agent.py`): "What happened at the gate around midnight?" makes the LLM call `list_events` and `list_alerts` with a time range, then answer from the results.

## Design Decisions and the Alternatives Rejected

| Decision | Why | Rejected alternative |
|---|---|---|
| Rules decide alerts; the LLM explains | Deterministic, testable, no hallucinated alerts, auditable | Ask the LLM "is this suspicious?" per frame: slow, costly, untestable |
| One perception schema for text and VLM | Tests on deterministic text, demo on real video, same downstream code | Separate pipelines for simulated and real data |
| Visits need absence evidence | A car parked all day is one visit; a car that left and came back is two | Count a new visit after any time gap: wrong across patrol gaps |
| Closed-loop holds | Turns one sighting into a measured dwell; loitering alert 60 s vs 360 s | Fixed route: simpler but slower on night incidents |
| SQLite + vectors in numpy | Thousands of frames; zero infrastructure; same interface could sit on pgvector or FAISS | A vector database for a prototype |
| bge-small embeddings via fastembed | ONNX, no PyTorch, small enough for a free host | CLIP image embeddings (good next step for real footage) |
| Hand-written tool-calling loop | About 60 lines; every step visible in the trace | LangGraph or LangChain agents: more moving parts to explain |
| Frame-difference filter before the VLM | Static scenes cost nothing; measurable saving | Describe every sampled frame |

## Honest Limitations

- Identical-looking objects merge (two workers in identical vests). A plate, a face crop or an appearance embedding would separate them.
- Dwell is a lower bound measured between sightings.
- Holding over one target delays coverage elsewhere: in the demo, the fuel-store alert came 5 minutes later in closed loop because the drone was watching the black sedan.
- The camera footprint is simplified to "the zone under the drone".
- Simulated frames are cleaner than real VLM output; the real-clip tab shows the messier case.

## Numbers for the Report (Demo Day, Seed 7)

- 9 expected alerts, 9 detected, 0 false alarms, in both modes.
- Median latency: 60 s closed loop versus 180 s open loop. Night loitering: 60 s versus 360 s. Fuel store: 600 s versus 300 s (the cost of holding).
- Random sweep (`scripts/evaluate.py --days 100`): 267 of 267 observable incidents detected, 0 false alarms. Before the hold fix it was 266 of 267; the miss was a second intruder arriving during a hold (see PROCESS_LOG.md).
- Run `python scripts/evaluate.py` yourself and quote your own output.

## Quiz Yourself

1. Why does a rule, not the LLM, decide whether an alert fires?
2. Where does the zone of a frame come from, and why not from the frame text?
3. What is a signature, and when do two different objects get the same one?
4. Why does the F150 count as two visits but the staff van as one?
5. What does `rejoin_s` do, and what bug does it prevent?
6. Why is the cooldown keyed by visit and not just by entity?
7. How does "show all truck events" get answered, and how does that differ from "someone crouching by the fence"?
8. What does the agent do if the API key is missing or the quota runs out?
9. Why is recall reported twice (overall and observable)?
10. Why did the fuel-store alert get slower in closed loop, and how would you fix it?
11. What happens at 500 properties? Name the first three things you would change.
12. What does the frame-difference filter save, and when does it stop helping (hint: a moving camera)?

Answers are in this document and the code comments. If one stumps you, ask Claude to explain that file and quiz you again.
