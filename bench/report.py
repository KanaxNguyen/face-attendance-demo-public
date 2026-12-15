"""Render docs/benchmark/*.json into docs/benchmark/RESULTS.md (numbers are copied, never edited)."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIR = ROOT / "docs" / "benchmark"
STAGES = ("detect", "landmarks", "embed", "match")


def fmt(v, nd=1):
    return "not measured" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def device_section(rep: dict) -> list[str]:
    info = rep["device_info"]
    lines = [f"## Device: `{rep['device']}`", "",
             f"{info.get('cpu')} · {info.get('cpu_count')} logical CPUs · {info.get('ram_gb')} GB RAM · "
             f"{info.get('platform')} · Python {info.get('python')}  ",
             "Versions: " + ", ".join(f"{k} {v}" for k, v in rep["versions"].items() if v) + "  ",
             f"Run started {rep['started']}; threads per backend = {rep['config']['threads']}; "
             f"{rep['config']['latency_frames']} timed 640×480 frames after {rep['config']['warmup']} warm-up; "
             f"gallery of {rep['config']['gallery_size']} identities. Wall-clock timings on a general-purpose machine "
             "with other applications open; background load was not controlled, so p95 values include interference.", ""]

    lines += ["### Latency per stage (ms, p50 / p95) and throughput", "",
              "| Backend | Detect | Landmarks (face mesh) | Embed | Match | **Per frame** | FPS (sequential) | Check-in compute, "
              f"{rep['config']['checkin_frames']} frames (p50 / p95 ms) |",
              "|---|---|---|---|---|---|---|---|"]
    for r in rep["results"]:
        lat = r["latency"]
        cells = [f"{lat[s]['p50_ms']:.1f} / {lat[s]['p95_ms']:.1f}" for s in STAGES]
        tot = lat["per_frame_total"]
        ci = r["checkin_server_compute"]
        lines.append(f"| {r['backend']} | " + " | ".join(cells) +
                     f" | **{tot['p50_ms']:.1f} / {tot['p95_ms']:.1f}** | {lat['fps_sequential']:.1f} | {ci['p50_ms']:.0f} / {ci['p95_ms']:.0f} |")
    lines += ["", "### Memory, size, accuracy (LFW, folds 1–9)", "",
              "| Backend | Peak RSS (MB) | Detector + embedder (MB) | Face mesh (MB) | Load (s) | Verification acc. (9-fold) | "
              "TAR@FAR=1e-2 | TAR@FAR=1e-3 | Detector misses |",
              "|---|---|---|---|---|---|---|---|---|"]
    for r in rep["results"]:
        lfw = r.get("lfw")
        if lfw:
            acc = f"{lfw['accuracy_mean'] * 100:.2f}% ± {lfw['accuracy_std'] * 100:.2f}"
            tars = {t["far_target"]: t for t in lfw["tar_at_far"]}
            t2 = f"{tars[0.01]['tar'] * 100:.2f}%"
            t3 = f"{tars[0.001]['tar'] * 100:.2f}%"
            miss = f"{lfw['detector_misses_center_crop']} / {lfw['images']}"
        else:
            acc = t2 = t3 = miss = "not measured"
        lines.append(f"| {r['backend']} | {r['peak_rss_mb']:.0f} | {r['model_mb']['detector_plus_embedder']:.1f} | "
                     f"{r['model_mb']['face_mesh_task']:.1f} | {r['load_seconds']:.1f} | {acc} | {t2} | {t3} | {miss} |")
    base = next((r for r in rep["results"] if r["backend"] == "torch" and r.get("lfw")), None)
    if base:
        lines += ["", "Accuracy change vs PyTorch FP32 (percentage points): " + ", ".join(
            f"{r['backend']} {(r['lfw']['accuracy_mean'] - base['lfw']['accuracy_mean']) * 100:+.2f}"
            for r in rep["results"] if r.get("lfw") and r is not base) + "."]
    lines.append("")
    return lines


def attack_section(rep: dict) -> list[str]:
    lines = [f"## Liveness presentation-attack test (`{rep['device']}`, backend {rep['backend']})", "",
             f"{rep['identities']} LFW identities (≥10 photos each), {rep['attacker_photos']} attacker photos, "
             f"random 2–3 challenges per attempt, match threshold {rep['threshold']:.4f}. "
             f"**Genuine pass rate: {rep['genuine_pass_rate']}.**", "",
             "| Attack | Attempts | Identity verified at baseline | Liveness passed | Attack success | Success given identity verified | Outcomes |",
             "|---|---|---|---|---|---|---|"]
    for a in rep["attacks"]:
        rate = "—" if a["attack_success_rate"] is None else f"{a['attack_success_rate'] * 100:.1f}%"
        cond = "—" if a["attack_success_rate_given_identity_verified"] is None else f"{a['attack_success_rate_given_identity_verified'] * 100:.1f}%"
        outcomes = ", ".join(f"{k.replace('LIVENESS_IN_PROGRESS', 'not passed by frame limit')}: {v}" for k, v in sorted(a["outcomes"].items()))
        lines.append(f"| {a['attack']} | {a['attempts']} | {a['identity_verified_at_baseline']} | {a['liveness_passed']} | {rate} | {cond} | {outcomes} |")
    lines += ["", "A3 photo availability per challenge (oracle attacker had a victim photo that satisfies it): " + ", ".join(
        f"{k} {v['photo_available']}/{v['needed']}" for k, v in sorted(rep["a3_challenge_feasibility"].items())) + ".", ""]
    return lines


def main() -> None:
    lines = ["# Benchmark results", "",
             "Generated by `python -m bench.report` from the JSON files in this folder. Every number below comes from "
             "`bench/benchmark.py` or `bench/liveness_attacks.py` runs; anything not run is marked *not measured*.", ""]
    files = sorted(DIR.glob("*.json"))
    devices = [json.loads(f.read_text()) for f in files if not f.name.startswith("liveness_attacks_")]
    attacks = [json.loads(f.read_text()) for f in files if f.name.startswith("liveness_attacks_")]
    for rep in devices:
        lines += device_section(rep)
    if not any(r["device"].startswith("rpi") for r in devices):
        lines += ["## Device: Raspberry Pi 5", "", "not measured — no edge board was available for this run. "
                  "Reproduce with the commands in the README (*Edge deployment*).", ""]
    for rep in attacks:
        lines += attack_section(rep)
    if not attacks:
        lines += ["## Liveness attack test", "", "not measured", ""]
    (DIR / "RESULTS.md").write_text("\n".join(lines))
    print(f"wrote {DIR / 'RESULTS.md'}")


if __name__ == "__main__":
    main()
