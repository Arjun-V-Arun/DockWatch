# Process Log

One entry per working session. Paste important prompts verbatim. This file feeds the "AI tool usage" section of the report and the process part of the video.

## Template

### <date, time>: <goal>
- **Prompt (verbatim):**
- **What came back:**
- **What was wrong or missing:**
- **What I changed and why:**
- **How I checked it:**

---

### 18 Dec 2026: Reading the Brief and Planning
- Read the assignment, listed deliverables and grading weights, planned the build by checkpoint (planning PDF made with Claude on the way to the airport).
- My decisions before prompting: <fill in: what you sketched on the flight, which incidents you wanted, what "innovation" you chose and why>

### 19 Dec 2026, 13:14: Building the Core With Claude
- **First prompt (verbatim):** "Alright let's start with the Agentic AI project"
- Defaults agreed at the start: Python and Streamlit; text parser for simulated frames and VLM for real frames with one shared JSON schema; SQLite plus embeddings; YAML rules decide alerts and the LLM explains; a hand-written tool-calling agent; innovation through visit counting by absence evidence, closed-loop drone re-tasking, an evaluation harness, and a frame-difference filter on the real clip.
- **What was wrong on the first runs, and fixed:**
  - The intruder moving from the gate to the fence was counted as a second visit. Fix: reappearing within 15 minutes counts as the same visit, so the move is logged as a move.
  - The random scenario generator gave two incidents the same description, so the second looked like the same person and was suppressed by the cooldown. Fix: distinct descriptions per incident, and cooldowns keyed by visit.
  - The evaluation counted a frame at the exact end of an incident as "observable". Fix: half-open time windows.
  - The Alerts tab crashed on telemetry alerts, which have no detections. Fix: guard for empty detections.
- **Finding I did not expect:** Holding the drone over one target delayed a second incident (fuel store, 300 s to 600 s). Kept as a reported trade-off.
- **Found by the random sweep:** In 60 random days, one incident was missed (seed 1033): a second person arrived at the gate while the drone was already holding for the first, and the 5-minute hold timer, started for the first person, ran out before the second had dwelt 2 minutes. Fix: a new target restarts the hold timer, with an overall cap of 10 minutes. Result: 267 of 267 observable incidents over 100 random days, 0 false alarms. Added a regression test.
- **How I checked it:** 62 tests; demo-day evaluation; 100-day random sweep; screenshots of every tab.

### <next session>
