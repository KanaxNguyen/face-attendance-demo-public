"""Export MTCNN (P/R/O-Net) and FaceNet InceptionResnetV1(vggface2) to ONNX.

Usage:  python -m fa_edge.export_onnx --out models/onnx
The exported graphs are checked against PyTorch on random input.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from facenet_pytorch import MTCNN, InceptionResnetV1


def _export(model: torch.nn.Module, sample: torch.Tensor, path: Path, outputs: list[str], dynamic: dict) -> None:
    model.eval()
    torch.onnx.export(model, sample, str(path), input_names=["input"], output_names=outputs,
                      dynamic_axes=dynamic, opset_version=17, do_constant_folding=True)


def _check(model: torch.nn.Module, path: Path, sample: torch.Tensor) -> float:
    import onnxruntime as ort

    with torch.inference_mode():
        ref = model(sample)
    ref = ref if isinstance(ref, (tuple, list)) else (ref,)
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    got = sess.run(None, {"input": sample.numpy()})
    return max(float(np.max(np.abs(r.numpy() - g))) for r, g in zip(ref, got))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="models/onnx")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)

    mtcnn = MTCNN(device=torch.device("cpu"))
    nets = [
        ("pnet", mtcnn.pnet, torch.randn(1, 3, 120, 160), ["reg", "prob"],
         {"input": {0: "n", 2: "h", 3: "w"}, "reg": {0: "n", 2: "oh", 3: "ow"}, "prob": {0: "n", 2: "oh", 3: "ow"}}),
        ("rnet", mtcnn.rnet, torch.randn(4, 3, 24, 24), ["reg", "prob"],
         {"input": {0: "n"}, "reg": {0: "n"}, "prob": {0: "n"}}),
        ("onet", mtcnn.onet, torch.randn(4, 3, 48, 48), ["reg", "landmarks", "prob"],
         {"input": {0: "n"}, "reg": {0: "n"}, "landmarks": {0: "n"}, "prob": {0: "n"}}),
    ]
    for name, net, sample, outputs, dynamic in nets:
        path = out / f"{name}.onnx"
        _export(net, sample, path, outputs, dynamic)
        print(f"{name}: max |torch - onnx| = {_check(net, path, sample):.2e}")

    facenet = InceptionResnetV1(pretrained="vggface2").eval()
    sample = torch.randn(2, 3, 160, 160)
    path = out / "facenet.onnx"
    _export(facenet, sample, path, ["embedding"], {"input": {0: "n"}, "embedding": {0: "n"}})
    print(f"facenet: max |torch - onnx| = {_check(facenet, path, sample):.2e}")


if __name__ == "__main__":
    main()
