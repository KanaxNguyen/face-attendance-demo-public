"""Reproducible edge benchmark: latency, throughput, memory, size and LFW accuracy per backend.

    python -m bench.benchmark                         # all backends on this machine
    python -m bench.benchmark --backends onnx-int8    # e.g. on a Raspberry Pi without PyTorch
    python -m bench.benchmark --quick                 # small smoke run

Every backend runs in its own subprocess so peak RSS is measured in isolation.
Results go to docs/benchmark/<device>.json and are merged into docs/benchmark/RESULTS.md
by ``python -m bench.report``.

Latency frames are 640x480 (typical webcam) built from LFW images: the 250x250
LFW photo is resized to 400x400 and centred on a neutral background.
Accuracy uses the standard LFW 6,000-pair protocol on folds 1-9 (fold 0 is held
out because it calibrated the INT8 model); verification accuracy is 9-fold
cross-validated, TAR@FAR is computed on all 5,400 fold 1-9 pairs.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import platform
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from bench.lfw import load_pairs, read_rgb  # noqa: E402

OUT_DIR = ROOT / "docs" / "benchmark"
STAGES = ("detect", "align_quality", "landmarks", "signals", "embed", "match")


# ------------------------------------------------------------------ helpers

def device_info() -> dict:
    info = {"platform": platform.platform(), "machine": platform.machine(), "python": platform.python_version(),
            "cpu_count": os.cpu_count()}
    try:
        if sys.platform == "darwin":
            info["cpu"] = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
            info["ram_gb"] = round(int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True)) / 2**30, 1)
        else:
            text = Path("/proc/cpuinfo").read_text()
            model = [l.split(":", 1)[1].strip() for l in text.splitlines() if l.lower().startswith(("model name", "model"))]
            info["cpu"] = model[-1] if model else platform.processor()
            mem = [l for l in Path("/proc/meminfo").read_text().splitlines() if l.startswith("MemTotal")]
            info["ram_gb"] = round(int(mem[0].split()[1]) / 2**20, 1) if mem else None
    except Exception as exc:  # pragma: no cover - informational only
        info["cpu_error"] = str(exc)
    return info


def peak_rss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / 2**20 if sys.platform == "darwin" else rss / 2**10


def pct(values, q) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), q)) if len(values) else float("nan")


def summary(values) -> dict:
    return {"p50_ms": round(pct(values, 50), 2), "p95_ms": round(pct(values, 95), 2),
            "mean_ms": round(float(np.mean(values)), 2) if len(values) else None, "n": len(values)}


def webcam_frame(rgb: np.ndarray) -> np.ndarray:
    import cv2

    canvas = np.full((480, 640, 3), 118, np.uint8)
    face = cv2.resize(rgb, (400, 400), interpolation=cv2.INTER_CUBIC)
    canvas[40:440, 120:520] = face
    return canvas


def fallback_align(rgb: np.ndarray) -> np.ndarray:
    """Centre crop used when the detector finds no face in an LFW image (same for every backend)."""
    import cv2

    h, w = rgb.shape[:2]
    return cv2.resize(rgb[h // 2 - 80:h // 2 + 80, w // 2 - 80:w // 2 + 80], (160, 160), interpolation=cv2.INTER_AREA)


# ------------------------------------------------------------------ accuracy maths

def best_threshold(scores: np.ndarray, labels: np.ndarray) -> float:
    candidates = np.unique(scores)
    accs = [((scores >= t) == labels).mean() for t in candidates]
    return float(candidates[int(np.argmax(accs))])


def kfold_accuracy(scores: np.ndarray, labels: np.ndarray, folds: np.ndarray) -> dict:
    accs, thresholds = [], []
    for f in np.unique(folds):
        train, test = folds != f, folds == f
        t = best_threshold(scores[train], labels[train])
        thresholds.append(t)
        accs.append(((scores[test] >= t) == labels[test]).mean())
    return {"accuracy_mean": round(float(np.mean(accs)), 4), "accuracy_std": round(float(np.std(accs)), 4),
            "threshold_mean": round(float(np.mean(thresholds)), 4), "folds": int(len(accs))}


def tar_at_far(scores: np.ndarray, labels: np.ndarray, far: float) -> dict:
    neg = np.sort(scores[~labels])[::-1]
    k = int(np.floor(far * len(neg)))  # at most k impostor pairs may pass
    threshold = float(neg[k]) + 1e-7 if k < len(neg) else float(neg[-1])
    tar = float((scores[labels] >= threshold).mean())
    real_far = float((scores[~labels] >= threshold).mean())
    return {"far_target": far, "tar": round(tar, 4), "far_actual": round(real_far, 5), "threshold": round(threshold, 4),
            "negatives": int(len(neg))}


# ------------------------------------------------------------------ worker (one backend per process)

def run_worker(backend: str, args) -> dict:
    t_start = time.perf_counter()
    from fa_edge.landmarks import FaceMeshLandmarker
    from fa_edge.liveness import LivenessConfig, LivenessSession
    from fa_edge.observe import GalleryIndex, observe_frame
    from fa_edge.pipelines import make_pipeline

    pipeline = make_pipeline(backend, threads=args.threads)
    landmarker = FaceMeshLandmarker()
    load_s = time.perf_counter() - t_start
    pairs = [p for p in load_pairs() if p.fold != 0]
    rng = np.random.default_rng(0)

    # Synthetic gallery: realistic matrix size for a school (the content does not affect timing).
    gal = rng.normal(size=(args.gallery_size, 512)).astype(np.float32)
    gal /= np.linalg.norm(gal, axis=1, keepdims=True)
    index = GalleryIndex({f"id{i}": v for i, v in enumerate(gal)})

    # ---- latency on 640x480 frames
    paths = sorted({p.a for p in pairs} | {p.b for p in pairs})
    rng.shuffle(paths)
    frames = [webcam_frame(read_rgb(p)) for p in paths[:args.latency_frames + args.warmup]]
    stage_times = {s: [] for s in STAGES}
    totals, faces = [], 0
    for i, frame in enumerate(frames):
        timings: dict[str, float] = {}
        t0 = time.perf_counter()
        obs = observe_frame(frame, pipeline, landmarker, index, 0.6, 0.05, "id0", timings)
        total = (time.perf_counter() - t0) * 1e3
        if i < args.warmup:
            continue
        totals.append(total)
        if obs.face_count == 1 and obs.embedding is not None:
            faces += 1
            for s in STAGES:
                stage_times[s].append(timings[s])
    latency = {s: summary(v) for s, v in stage_times.items()}
    latency["per_frame_total"] = summary(totals)
    latency["fps_sequential"] = round(1000.0 / float(np.mean(totals)), 2)
    latency["frames_with_one_face"] = faces

    # ---- end-to-end server compute of a check-in: JPEG decode + observe + liveness update.
    from PIL import Image

    def to_jpeg_b64(rgb):
        buf = io.BytesIO()
        Image.fromarray(rgb).save(buf, format="JPEG", quality=85)
        return base64.b64encode(buf.getvalue()).decode()

    def decode(b64):
        with Image.open(io.BytesIO(base64.b64decode(b64))) as im:
            return np.asarray(im.convert("RGB"))

    payloads = [to_jpeg_b64(f) for f in frames[args.warmup:args.warmup + args.checkin_frames * args.checkins]]
    checkin_ms = []
    for c in range(args.checkins):
        sess = LivenessSession("n", "o", ["TURN_LEFT", "SMILE", "BLINK"], time.time(), LivenessConfig(ttl_seconds=1e9))
        t0 = time.perf_counter()
        for b64 in payloads[c * args.checkin_frames:(c + 1) * args.checkin_frames]:
            sess.update(observe_frame(decode(b64), pipeline, landmarker, index, 0.6, 0.05, "id0"))
        checkin_ms.append((time.perf_counter() - t0) * 1e3)
    checkin = {"frames_per_checkin": args.checkin_frames, **summary(checkin_ms)}

    # ---- LFW verification accuracy (detector + alignment + embedder; landmarks not involved)
    accuracy = None
    if not args.skip_accuracy:
        cache: dict[Path, np.ndarray] = {}
        no_face = 0
        from fa_edge.align import align_from_eyes

        for path in sorted({p.a for p in pairs} | {p.b for p in pairs}):
            rgb = read_rgb(path)
            boxes, _, lm = pipeline.detect(rgb)
            if boxes is None:
                no_face += 1
                aligned = fallback_align(rgb)
            else:
                # LFW is centred on the subject: take the detection closest to the centre.
                centres = (boxes[:, :2] + boxes[:, 2:]) / 2
                k = int(np.argmin(np.linalg.norm(centres - np.array(rgb.shape[1::-1]) / 2, axis=1)))
                aligned = align_from_eyes(rgb, lm[k])
            cache[path] = pipeline.embed(aligned)
        scores = np.array([float(cache[p.a] @ cache[p.b]) for p in pairs])
        labels = np.array([p.same for p in pairs])
        folds = np.array([p.fold for p in pairs])
        accuracy = {"pairs": len(pairs), "images": len(cache), "detector_misses_center_crop": no_face,
                    **kfold_accuracy(scores, labels, folds),
                    "tar_at_far": [tar_at_far(scores, labels, f) for f in (1e-2, 1e-3)],
                    "same_pair_cos_p5": round(pct(scores[labels], 5), 4),
                    "diff_pair_cos_p95": round(pct(scores[~labels], 95), 4),
                    "diff_pair_cos_max": round(float(scores[~labels].max()), 4)}
        if args.dump_scores:
            np.save(args.dump_scores, scores)

    mesh_bytes = landmarker.model_path.stat().st_size
    landmarker.close()  # avoids a noisy MediaPipe __del__ error at interpreter shutdown
    return {
        "backend": backend, "threads": args.threads, "load_seconds": round(load_s, 2),
        "model_mb": {"detector_plus_embedder": round(pipeline.model_bytes() / 1e6, 2),
                     "face_mesh_task": round(mesh_bytes / 1e6, 2)},
        "latency": latency, "checkin_server_compute": checkin, "lfw": accuracy,
        "peak_rss_mb": round(peak_rss_mb(), 1),
    }


# ------------------------------------------------------------------ driver

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backends", nargs="+", default=["torch", "onnx", "onnx-int8"])
    parser.add_argument("--device-name", default=None, help="label for the result file, e.g. mac-m1pro or rpi5")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--latency-frames", type=int, default=300)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--checkins", type=int, default=20)
    parser.add_argument("--checkin-frames", type=int, default=10)
    parser.add_argument("--gallery-size", type=int, default=1000)
    parser.add_argument("--skip-accuracy", action="store_true")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--worker", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--worker-out", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--dump-scores", default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.quick:
        args.latency_frames, args.checkins, args.skip_accuracy = 30, 3, True

    if args.worker:
        result = run_worker(args.worker, args)
        Path(args.worker_out).write_text(json.dumps(result))
        return

    device = args.device_name or platform.node().split(".")[0].lower()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report = {"device": device, "device_info": device_info(), "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
              "config": {k: v for k, v in vars(args).items() if not k.startswith("worker") and k != "dump_scores"},
              "versions": {}, "results": []}
    for mod in ("onnxruntime", "torch", "mediapipe", "numpy", "cv2"):
        try:
            report["versions"][mod] = __import__(mod).__version__
        except Exception:
            report["versions"][mod] = None
    for backend in args.backends:
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
            out = tmp.name
        cmd = [sys.executable, "-m", "bench.benchmark", "--worker", backend, "--worker-out", out,
               "--threads", str(args.threads), "--latency-frames", str(args.latency_frames), "--warmup", str(args.warmup),
               "--checkins", str(args.checkins), "--checkin-frames", str(args.checkin_frames),
               "--gallery-size", str(args.gallery_size)]
        if args.skip_accuracy:
            cmd.append("--skip-accuracy")
        if not args.skip_accuracy:
            raw = ROOT / "bench" / "results" / "raw"
            raw.mkdir(parents=True, exist_ok=True)
            cmd += ["--dump-scores", str(raw / f"scores_{device}_{backend}.npy")]
        print(f"[{backend}] running…", flush=True)
        t0 = time.time()
        subprocess.run(cmd, check=True, cwd=ROOT)
        result = json.loads(Path(out).read_text())
        os.unlink(out)
        result["wall_seconds"] = round(time.time() - t0, 1)
        report["results"].append(result)
        print(json.dumps({k: result[k] for k in ("backend", "peak_rss_mb")} |
                         {"frame_p50": result["latency"]["per_frame_total"]["p50_ms"],
                          "lfw_acc": (result["lfw"] or {}).get("accuracy_mean")}), flush=True)
    path = OUT_DIR / f"{device}.json"
    path.write_text(json.dumps(report, indent=2))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
