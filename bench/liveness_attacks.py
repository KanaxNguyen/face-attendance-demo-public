"""Presentation-attack test for the challenge-response liveness, using real LFW photos.

No live person was available, so only *attack* attempts are measured here; the
genuine pass rate (live students completing the challenges) is NOT measured.

Each victim is an LFW identity with >= 10 photos: 3 photos build the enrolled
prototype, the others are the attacker's material. Every frame goes through the
real server path (fa_edge.observe.observe_frame: detector, quality gate, FaceNet,
face-mesh, gallery match) and the real LivenessSession, with a random challenge
sequence per attempt.

Attacks
  A1 static photo    one frontal photo of the victim held still (90 frames)
  A2 hand-held print  the same photo with random 3D tilt (±30°), in-plane roll,
                      scale, shift, brightness and blur per frame (90 frames)
  A3 photo sequence   an *oracle* attacker who knows the thresholds swaps between
                      the victim's photos, picking for each challenge a photo that
                      satisfies it (and a neutral one in between)

    python -m bench.liveness_attacks --backend onnx-int8
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from bench.benchmark import webcam_frame  # noqa: E402
from bench.lfw import DEFAULT_LFW, read_rgb  # noqa: E402
from fa_edge.align import align_from_eyes  # noqa: E402
from fa_edge.liveness import (BLINK, LOOK_UP, SMILE, TURN_LEFT, TURN_RIGHT, FrameObservation,  # noqa: E402
                              LivenessConfig, LivenessSession, issue_challenges)

OUT = ROOT / "docs" / "benchmark"


def tilt(rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Perspective view of a flat photo rotated in 3D, plus photometric jitter."""
    h, w = rgb.shape[:2]
    rx, ry = np.radians(rng.uniform(-30, 30, size=2))
    rz = np.radians(rng.uniform(-10, 10))
    scale, (tx, ty) = rng.uniform(0.85, 1.15), rng.uniform(-30, 30, size=2)
    f = 1.2 * max(h, w)
    corners = np.array([[-w / 2, -h / 2, 0], [w / 2, -h / 2, 0], [w / 2, h / 2, 0], [-w / 2, h / 2, 0]], float) * scale
    Rx = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]])
    Ry = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
    Rz = np.array([[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]])
    pts = corners @ (Rz @ Ry @ Rx).T + [0, 0, f]
    proj = (pts[:, :2] * f / pts[:, 2:3]) + [w / 2 + tx, h / 2 + ty]
    H = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), np.float32(proj))
    out = cv2.warpPerspective(rgb, H, (w, h), borderValue=(118, 118, 118))
    out = np.clip(out.astype(np.float32) * rng.uniform(0.8, 1.2), 0, 255).astype(np.uint8)
    sigma = rng.uniform(0, 1.0)
    return cv2.GaussianBlur(out, (0, 0), sigma) if sigma > 0.2 else out


def satisfies(name: str, s, base, c: LivenessConfig) -> bool:
    if name == TURN_LEFT:
        return s.yaw - base.yaw >= c.turn_yaw
    if name == TURN_RIGHT:
        return base.yaw - s.yaw >= c.turn_yaw
    if name == LOOK_UP:
        return base.pitch - s.pitch >= c.look_up_delta
    if name == SMILE:
        return s.mouth >= base.mouth * c.smile_fraction
    if name == BLINK:
        return s.ear <= base.ear * c.eyes_closed_fraction
    raise ValueError(name)


def run_session(challenges, observations, config) -> dict:
    sess = LivenessSession("n", "o", list(challenges), issued_at=0.0, config=config)
    result = {"status": "LIVENESS_IN_PROGRESS"}
    for i, obs in enumerate(observations):
        result = sess.update(obs, now=0.25 * (i + 1))
        if result["status"] != "LIVENESS_IN_PROGRESS":
            break
    baseline_ok = sess.state != "BASELINE"
    return {"status": result["status"], "reason": result.get("reason"), "baseline_ok": baseline_ok,
            "steps_done": sess.index, "frames": sess.frames}


def summarize(name: str, runs: list[dict]) -> dict:
    n = len(runs)
    verified = [r for r in runs if r["baseline_ok"]]
    passed = sum(r["status"] == "LIVENESS_PASSED" for r in runs)
    return {"attack": name, "attempts": n, "identity_verified_at_baseline": len(verified),
            "liveness_passed": passed, "attack_success_rate": round(passed / n, 4) if n else None,
            "attack_success_rate_given_identity_verified": round(passed / len(verified), 4) if verified else None,
            "outcomes": dict(Counter(r["reason"] or r["status"] for r in runs))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backend", default="onnx-int8")
    parser.add_argument("--threshold", type=float, default=None, help="default: LFW CV threshold from docs/benchmark")
    parser.add_argument("--min-images", type=int, default=10)
    parser.add_argument("--a2-identities", type=int, default=60)
    parser.add_argument("--frames", type=int, default=90)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device-name", default="mac-m1pro")
    args = parser.parse_args()

    from fa_edge.landmarks import FaceMeshLandmarker
    from fa_edge.observe import GalleryIndex, observe_frame
    from fa_edge.pipelines import make_pipeline

    threshold = args.threshold
    bench_file = OUT / f"{args.device_name}.json"
    if threshold is None and bench_file.is_file():
        for r in json.loads(bench_file.read_text())["results"]:
            if r["backend"] == args.backend and r.get("lfw"):
                threshold = r["lfw"]["threshold_mean"]
    if threshold is None:
        raise SystemExit("No threshold: run bench.benchmark first or pass --threshold")
    margin = 0.05
    config = LivenessConfig(max_frames=args.frames, ttl_seconds=1e9)

    pipeline, landmarker = make_pipeline(args.backend), FaceMeshLandmarker()
    people = sorted(d for d in (DEFAULT_LFW / "lfw_funneled").iterdir()
                    if d.is_dir() and len(list(d.glob("*.jpg"))) >= args.min_images)
    print(f"{len(people)} identities with >= {args.min_images} photos; threshold {threshold:.4f}", flush=True)

    # Enrol: mean of 3 aligned embeddings per person.
    gallery, pools = {}, {}
    for d in people:
        imgs = sorted(d.glob("*.jpg"))
        embs = []
        for p in imgs[:3]:
            rgb = webcam_frame(read_rgb(p))
            boxes, _, lm = pipeline.detect(rgb)
            if boxes is not None:
                k = int(np.argmax((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])))
                embs.append(pipeline.embed(align_from_eyes(rgb, lm[k])))
        if embs:
            v = np.mean(embs, axis=0)
            gallery[d.name] = v / np.linalg.norm(v)
            pools[d.name] = imgs[3:]
    index = GalleryIndex(gallery)

    # Observe every attacker photo once through the real server path.
    t0 = time.time()
    observed: dict[str, list[FrameObservation]] = {}
    frames_by_name: dict[str, list[np.ndarray]] = {}
    for name, imgs in pools.items():
        frames = [webcam_frame(read_rgb(p)) for p in imgs]
        frames_by_name[name] = frames
        observed[name] = [observe_frame(f, pipeline, landmarker, index, threshold, margin, name) for f in frames]
    print(f"observed {sum(map(len, observed.values()))} attacker photos in {time.time() - t0:.0f}s", flush=True)

    rng_py = random.Random(args.seed)
    rng_np = np.random.default_rng(args.seed)
    a1, a2, a3 = [], [], []
    feasibility = Counter()
    needed = Counter()
    for n_id, name in enumerate(sorted(observed)):
        obs = observed[name]
        challenges = issue_challenges(rng_py, config)
        usable = [i for i, o in enumerate(obs) if o.signals is not None and o.identity_match and abs(o.signals.yaw) <= config.frontal_yaw]
        if not usable:
            # No frontal photo that verifies as the victim: attacks cannot even start; count as failures.
            for runs in (a1, a3):
                runs.append({"status": "LIVENESS_FAILED", "reason": "NO_USABLE_PHOTO", "baseline_ok": False, "steps_done": 0, "frames": 0})
            continue
        frontal = min(usable, key=lambda i: abs(obs[i].signals.yaw))

        # A1 static photo
        a1.append(run_session(challenges, [obs[frontal]] * args.frames, config))

        # A2 hand-held print (subset of identities: every frame runs the full pipeline)
        if n_id < args.a2_identities:
            src = frames_by_name[name][frontal]
            sess_obs = (observe_frame(tilt(src, rng_np), pipeline, landmarker, index, threshold, margin, name) for _ in range(args.frames))
            a2.append(run_session(challenges, sess_obs, config))

        # A3 oracle photo sequence
        base_pair = sorted(usable, key=lambda i: abs(obs[i].signals.yaw))[:2]
        if len(base_pair) < 2:
            base_pair = base_pair * 2
        base = LivenessSession("x", "x", ["SMILE"], 0, config)
        base.baseline = [obs[i].signals for i in base_pair]
        b = base._base()
        seq = [obs[i] for i in base_pair]
        ok = True
        for ch in challenges:
            needed[ch] += 1
            candidates = [o for o in obs if o.signals is not None and o.face_count == 1 and not o.other_identity
                          and float(np.dot(seq[0].embedding, o.embedding)) >= config.continuity_min
                          and satisfies(ch, o.signals, b, config)]
            if not candidates:
                ok = False
                break
            feasibility[ch] += 1
            best = max(candidates, key=lambda o: float(np.dot(seq[0].embedding, o.embedding)))
            seq += [obs[frontal], best] + ([obs[frontal]] if ch == BLINK else [])
        if not ok:
            seq += [obs[frontal]] * (args.frames - len(seq))
        a3.append(run_session(challenges, seq, config))

    report = {
        "device": args.device_name, "backend": args.backend, "threshold": threshold, "margin": margin,
        "identities": len(observed), "attacker_photos": sum(map(len, observed.values())),
        "config": {k: getattr(config, k) for k in config.__dataclass_fields__},
        "genuine_pass_rate": "not measured (no live participants)",
        "attacks": [summarize("A1_static_photo", a1), summarize("A2_handheld_print_tilt", a2),
                    summarize("A3_oracle_photo_sequence", a3)],
        "a3_challenge_feasibility": {ch: {"needed": needed[ch], "photo_available": feasibility[ch]} for ch in needed},
    }
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"liveness_attacks_{args.device_name}.json"
    path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report["attacks"], indent=2))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
