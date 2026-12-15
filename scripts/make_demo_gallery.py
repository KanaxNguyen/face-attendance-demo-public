"""Build a *demo* gallery from public LFW identities so the app can run without anyone's real biometrics.

    python scripts/make_demo_gallery.py --backend onnx-int8 --people 5 --threshold 0.42

Writes models/student_database.pkl and models/optimal_threshold.pkl (both git-ignored).
Use the 9-fold LFW threshold for your backend from docs/benchmark/<device>.json.
Never commit galleries; never build one from real students without informed consent.
"""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from bench.lfw import DEFAULT_LFW, read_rgb  # noqa: E402
from fa_edge.align import align_from_eyes  # noqa: E402
from fa_edge.pipelines import make_pipeline  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", default="onnx-int8")
    parser.add_argument("--people", type=int, default=5)
    parser.add_argument("--threshold", type=float, required=True)
    args = parser.parse_args()
    pipeline = make_pipeline(args.backend)
    people = sorted((d for d in (DEFAULT_LFW / "lfw_funneled").iterdir() if d.is_dir() and len(list(d.glob("*.jpg"))) >= 20),
                    key=lambda d: d.name)[: args.people]
    gallery = {}
    for d in people:
        embs = []
        for p in sorted(d.glob("*.jpg"))[:5]:
            rgb = read_rgb(p)
            boxes, _, lm = pipeline.detect(rgb)
            if boxes is not None:
                embs.append(pipeline.embed(align_from_eyes(rgb, lm[0])))
        v = np.mean(embs, axis=0)
        gallery[d.name] = (v / np.linalg.norm(v)).astype(np.float32)
    (ROOT / "models" / "student_database.pkl").write_bytes(pickle.dumps(gallery))
    (ROOT / "models" / "optimal_threshold.pkl").write_bytes(pickle.dumps(float(args.threshold)))
    print(f"demo gallery: {list(gallery)}; threshold {args.threshold}")


if __name__ == "__main__":
    main()
