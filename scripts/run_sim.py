"""Run the simulated day through the agent and build the database the dashboard reads.

    python scripts/run_sim.py                # closed loop (agent can re-task the drone)
    python scripts/run_sim.py --open-loop    # baseline: fixed route, agent only watches
    python scripts/run_sim.py --seed 11 --out data/other.db

Also writes the raw inputs (text frames, telemetry) and the ground truth to
data/sim/, so you can show what the feed looks like.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dockwatch.config import DATA_DIR  # noqa: E402
from dockwatch.evaluation import evaluate  # noqa: E402
from dockwatch.index import FrameIndex  # noqa: E402
from dockwatch.pipeline import Pipeline  # noqa: E402
from dockwatch.simulator import export_text_frames, run  # noqa: E402
from dockwatch.world import default_scenario  # noqa: E402


def build(seed: int = 7, closed_loop: bool = True, out: Path | None = None, embed: bool = True) -> dict:
    scenario = default_scenario(seed)
    out = out or DATA_DIR / ("dockwatch.db" if closed_loop else "dockwatch_open_loop.db")
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()
    index = FrameIndex(out)
    pipe = Pipeline(index, policy_enabled=closed_loop)
    t0 = time.time()
    stats = run(scenario, pipe.process, pipe.on_patrol, closed_loop=closed_loop)
    pipe.finish()
    elapsed = time.time() - t0
    metrics = evaluate(index, scenario)
    index.set_meta("scenario", scenario.name)
    index.set_meta("mode", "closed_loop" if closed_loop else "open_loop")
    index.set_meta("sim_stats", stats)
    index.set_meta("metrics", metrics)
    index.set_meta("processing_s", round(elapsed, 2))
    if embed:
        index.set_meta("embedder", index.build_embeddings())
    index.commit()
    return {"db": str(out), "stats": stats, "metrics": metrics, "seconds": round(elapsed, 2)}


def export_raw(seed: int = 7) -> None:
    frames, telemetry = export_text_frames(default_scenario(seed), closed_loop=False)
    d = DATA_DIR / "sim"
    d.mkdir(parents=True, exist_ok=True)
    (d / "frames.txt").write_text("\n".join(frames))
    (d / "telemetry.jsonl").write_text("\n".join(json.dumps(r) for r in telemetry))
    gt = [{"rule_id": e.rule_id, "zones": e.zones, "start": e.start.isoformat(), "end": e.end.isoformat(),
           "note": e.note} for e in default_scenario(seed).expected]
    (d / "ground_truth.json").write_text(json.dumps(gt, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--open-loop", action="store_true")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--no-embed", action="store_true")
    args = ap.parse_args()
    res = build(args.seed, not args.open_loop, args.out, not args.no_embed)
    export_raw(args.seed)
    m = res["metrics"]
    print(f"Built {res['db']} in {res['seconds']} s: {res['stats']['frames']} frames")
    print(f"Alerts: {m['alerts_total']}  precision {m['precision']:.2f}  recall {m['recall']:.2f}  "
          f"median latency {m['median_latency_s']} s")
