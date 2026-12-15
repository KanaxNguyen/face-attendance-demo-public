"""Static INT8 (QDQ) quantisation of the FaceNet ONNX graph.

Calibration uses aligned faces from LFW fold 0 only; the benchmark reports
accuracy on folds 1-9 so calibration images never overlap the test pairs.

Usage:  python -m fa_edge.quantize --onnx-dir models/onnx --calib 300
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from .align import align_from_eyes, facenet_input

ROOT = Path(__file__).resolve().parent.parent


def calibration_faces(limit: int) -> list[np.ndarray]:
    sys.path.insert(0, str(ROOT))
    from bench.lfw import load_pairs, read_rgb
    from .mtcnn_onnx import OnnxMTCNN

    detector = OnnxMTCNN(ROOT / "models" / "onnx")
    seen, faces = set(), []
    for pair in load_pairs():
        if pair.fold != 0:
            continue
        for path in (pair.a, pair.b):
            if path in seen:
                continue
            seen.add(path)
            rgb = read_rgb(path)
            boxes, _, landmarks = detector.detect(rgb)
            if boxes is None:
                continue
            faces.append(facenet_input(align_from_eyes(rgb, landmarks[0])))
            if len(faces) >= limit:
                return faces
    return faces


def main() -> None:
    from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx-dir", default=str(ROOT / "models" / "onnx"))
    parser.add_argument("--calib", type=int, default=300)
    parser.add_argument("--per-channel", action="store_true", default=True)
    args = parser.parse_args()
    onnx_dir = Path(args.onnx_dir)

    faces = calibration_faces(args.calib)
    print(f"calibration faces: {len(faces)} (LFW fold 0)")

    class Reader(CalibrationDataReader):
        def __init__(self):
            self._it = iter({"input": f} for f in faces)

        def get_next(self):
            return next(self._it, None)

    pre = onnx_dir / "facenet_pre.onnx"
    quant_pre_process(str(onnx_dir / "facenet.onnx"), str(pre))
    out = onnx_dir / "facenet_int8.onnx"
    quantize_static(str(pre), str(out), Reader(), quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                    per_channel=args.per_channel, calibrate_method=CalibrationMethod.MinMax)
    pre.unlink(missing_ok=True)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
