"""Run a real aerial clip through the same pipeline.

    python scripts/describe_video.py --video clip.mp4 --zone parking_lot --licence-url https://...

Steps:
1. Sample the clip at --fps (default 1 frame per second).
2. Cascade: compare each sampled frame with the last frame sent to the VLM
   (mean absolute difference on a small greyscale copy). Only frames that
   changed by more than --diff, or that are --max-gap seconds old, go to the
   VLM; the rest reuse the previous description. This is the cost-control
   idea from the report, measured on real footage.
3. Each VLM reply (JSON in the shared schema) is cached on disk by image hash,
   so reruns are free and the deployed app never needs to call the VLM.
4. Synthetic telemetry (drone hovering over --zone) is attached, and frames go
   through the normal pipeline into data/video.db.
5. A one-sentence summary of the whole clip is written by the LLM.

Use --dry-run to test the plumbing without an API key (descriptions are placeholders).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dockwatch.config import DATA_DIR, ROOT  # noqa: E402
from dockwatch.geo import to_latlon, zone_centroid  # noqa: E402
from dockwatch.index import FrameIndex  # noqa: E402
from dockwatch.llm import get_llm  # noqa: E402
from dockwatch.models import RawFrame, Telemetry  # noqa: E402
from dockwatch.perception import VLMPerception  # noqa: E402
from dockwatch.pipeline import Pipeline  # noqa: E402

VIDEO_DIR = DATA_DIR / "video"


def small_gray(img: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(cv2.resize(img, (160, 90)), cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(g, (5, 5), 0)


def summarise(descriptions: list[str], llm) -> str:
    uniq = list(dict.fromkeys(d for d in descriptions if d))
    if llm is None or not uniq:
        return f"An aerial clip of {len(descriptions)} sampled frames; scenes include: " + "; ".join(uniq[:3])
    prompt = ("These are time-ordered descriptions of frames from one drone security video:\n- " +
              "\n- ".join(uniq[:80]) + "\n\nWrite ONE sentence (max 35 words) summarising the whole video for a "
              "security log. Plain English, no preamble.")
    return llm.complete(prompt, temperature=0.2, max_tokens=120)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True, type=Path)
    ap.add_argument("--zone", default="parking_lot")
    ap.add_argument("--start", default="2026-12-18T14:00:00", help="clock time given to the first frame")
    ap.add_argument("--fps", type=float, default=1.0)
    ap.add_argument("--diff", type=float, default=6.0, help="change threshold (0-255 mean abs diff)")
    ap.add_argument("--max-gap", type=float, default=10.0, help="re-describe at least this often (s)")
    ap.add_argument("--max-frames", type=int, default=240)
    ap.add_argument("--licence-url", default="")
    ap.add_argument("--out", type=Path, default=DATA_DIR / "video.db")
    ap.add_argument("--work-dir", type=Path, default=VIDEO_DIR, help="where frames and the VLM cache go")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    llm = None if args.dry_run else get_llm()
    if llm is None and not args.dry_run:
        sys.exit("No GROQ_API_KEY / GEMINI_API_KEY found. Set one in .env, or use --dry-run.")
    vlm = VLMPerception(llm.client, llm.vision_model) if llm else None

    frames_dir, cache_dir = args.work_dir / "frames", args.work_dir / "cache"
    if frames_dir.exists():
        shutil.rmtree(frames_dir)          # old frames from a previous clip
    frames_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        sys.exit(f"Cannot open {args.video}")
    native = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, round(native / args.fps))
    start = datetime.fromisoformat(args.start)

    sampled, last_ref, last_payload, last_t = [], None, None, None
    stats = {"sampled": 0, "vlm_calls": 0, "cache_hits": 0, "reused": 0}
    i = 0
    while len(sampled) < args.max_frames:
        ok, img = cap.read()
        if not ok:
            break
        if i % step:
            i += 1
            continue
        t = start + timedelta(seconds=i / native)
        h, w = img.shape[:2]
        img_s = cv2.resize(img, (640, int(h * 640 / w)))
        n = len(sampled)
        fpath = (frames_dir / f"{n:04d}.jpg").resolve()
        cv2.imwrite(str(fpath), img_s, [cv2.IMWRITE_JPEG_QUALITY, 82])
        rel = Path(os.path.relpath(fpath, ROOT)).as_posix() if fpath.is_relative_to(ROOT) else fpath.as_posix()
        g = small_gray(img_s)
        diff = float(np.mean(cv2.absdiff(g, last_ref))) if last_ref is not None else 999.0
        stale = last_t is None or (t - last_t).total_seconds() >= args.max_gap
        if diff >= args.diff or stale or last_payload is None:
            key = hashlib.sha1((ROOT / rel).read_bytes()).hexdigest()[:20]
            cpath = cache_dir / f"{key}.json"
            if cpath.exists():
                payload = json.loads(cpath.read_text())
                stats["cache_hits"] += 1
            elif vlm:
                payload = vlm.describe_image(ROOT / rel)
                cpath.write_text(json.dumps(payload))
                stats["vlm_calls"] += 1
            else:
                payload = {"description": f"[dry run] frame {n}, change {diff:.1f}", "objects": []}
            last_ref, last_payload, last_t = g, payload, t
            payload = {**payload, "_reused": False, "_diff": round(diff, 1)}
        else:
            payload = {**last_payload, "_reused": True, "_diff": round(diff, 1)}
            stats["reused"] += 1
        sampled.append((n, t, rel, payload))
        stats["sampled"] += 1
        i += 1
    cap.release()
    if not sampled:
        sys.exit("No frames read from the video.")

    if args.out.exists():
        args.out.unlink()
    ix = FrameIndex(args.out)
    pipe = Pipeline(ix, policy_enabled=False)
    lat, lon = to_latlon(*zone_centroid(args.zone))
    for n, t, rel, payload in sampled:
        tele = Telemetry(t, lat, lon, 60, 0, round(90 - 0.02 * n, 1), 4.0, "hold")
        pipe.process(RawFrame(n, t, "video", image_path=rel, vlm=payload), [tele])
    pipe.finish()
    summary = summarise([p.get("description", "") for _, _, _, p in sampled], llm)
    ix.set_meta("scenario", f"Real clip: {args.video.name}")
    ix.set_meta("video", {"file": args.video.name, "licence_url": args.licence_url, "zone": args.zone,
                          "native_fps": native, "sample_fps": args.fps, "diff_threshold": args.diff,
                          "vlm_model": llm.vision_model if llm else "dry-run", **stats})
    ix.set_meta("video_summary", summary)
    ix.set_meta("embedder", ix.build_embeddings())
    ix.commit()
    sent = stats["vlm_calls"] + stats["cache_hits"]
    print(f"{stats['sampled']} frames sampled; {sent} described by the VLM ({stats['vlm_calls']} new calls, "
          f"{stats['cache_hits']} from cache); {stats['reused']} reused by the change filter "
          f"({100 * stats['reused'] / stats['sampled']:.0f}% saved).")
    print("Summary:", summary)
    print("Wrote", args.out)


if __name__ == "__main__":
    main()
