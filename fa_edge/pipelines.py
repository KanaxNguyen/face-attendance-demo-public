"""Interchangeable detector + embedder backends.

* ``torch``     facenet-pytorch MTCNN + InceptionResnetV1 (FP32), the original path
* ``onnx``      ONNX Runtime FP32 graphs exported by ``fa_edge.export_onnx`` (no PyTorch needed)
* ``onnx-int8`` same detector, FaceNet statically quantised to INT8 by ``fa_edge.quantize``

All backends share the same numpy alignment and quality code, so only the
neural-network execution differs between them.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from .align import facenet_input, l2_normalize

BACKENDS = ("torch", "onnx", "onnx-int8")
DEFAULT_ONNX_DIR = Path(__file__).resolve().parent.parent / "models" / "onnx"


class FacePipeline:
    name = "base"
    model_files: list[Path] = []

    def detect(self, rgb: np.ndarray):
        """(boxes Nx4, probs N, landmarks Nx5x2) or (None, None, None)."""
        raise NotImplementedError

    def embed(self, aligned: np.ndarray) -> np.ndarray:
        """Unit 512-D embedding for one aligned 160x160 RGB uint8 face."""
        raise NotImplementedError

    def model_bytes(self) -> int:
        return sum(p.stat().st_size for p in self.model_files if p.is_file())


class TorchPipeline(FacePipeline):
    name = "torch"

    def __init__(self, threads: int | None = None):
        import torch
        from facenet_pytorch import MTCNN, InceptionResnetV1

        if threads:
            torch.set_num_threads(threads)
        self._torch = torch
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.mtcnn = MTCNN(image_size=160, margin=20, keep_all=True, post_process=False, device=self.device)
        self.facenet = InceptionResnetV1(pretrained="vggface2").eval().to(self.device)
        from torch.hub import _get_torch_home

        hub = Path(_get_torch_home()) / "checkpoints" / "20180402-114759-vggface2.pt"  # where facenet-pytorch caches it
        import facenet_pytorch

        data = Path(facenet_pytorch.__file__).parent / "data"
        self.model_files = [hub, data / "pnet.pt", data / "rnet.pt", data / "onet.pt"]

    def detect(self, rgb):
        boxes, probs, landmarks = self.mtcnn.detect(rgb, landmarks=True)
        if boxes is None or len(boxes) == 0:
            return None, None, None
        return np.asarray(boxes, np.float32), np.asarray(probs, np.float32), np.asarray(landmarks, np.float32)

    def embed(self, aligned):
        tensor = self._torch.from_numpy(facenet_input(aligned)).to(self.device)
        with self._torch.inference_mode():
            out = self.facenet(tensor).cpu().numpy()
        return l2_normalize(out)


class OnnxPipeline(FacePipeline):
    def __init__(self, model_dir: str | os.PathLike | None = None, int8: bool = False, threads: int | None = None):
        import onnxruntime as ort

        from .mtcnn_onnx import OnnxMTCNN

        model_dir = Path(model_dir or os.getenv("ONNX_MODEL_DIR", DEFAULT_ONNX_DIR))
        threads = threads or int(os.getenv("ORT_THREADS", "2"))
        self.name = "onnx-int8" if int8 else "onnx"
        facenet_path = model_dir / ("facenet_int8.onnx" if int8 else "facenet.onnx")
        for path in [facenet_path] + [model_dir / f"{n}.onnx" for n in ("pnet", "rnet", "onet")]:
            if not path.is_file():
                raise FileNotFoundError(f"{path} is missing. Run: python -m fa_edge.export_onnx"
                                        + (" && python -m fa_edge.quantize" if int8 else ""))
        self.detector = OnnxMTCNN(model_dir, threads=threads)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(facenet_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.model_files = [facenet_path] + [model_dir / f"{n}.onnx" for n in ("pnet", "rnet", "onet")]

    def detect(self, rgb):
        return self.detector.detect(rgb)

    def embed(self, aligned):
        return l2_normalize(self.session.run(None, {"input": facenet_input(aligned)})[0])


def make_pipeline(backend: str | None = None, threads: int | None = None) -> FacePipeline:
    backend = (backend or os.getenv("FA_BACKEND", "torch")).lower()
    if backend == "torch":
        return TorchPipeline(threads=threads)
    if backend == "onnx":
        return OnnxPipeline(threads=threads)
    if backend == "onnx-int8":
        return OnnxPipeline(int8=True, threads=threads)
    raise ValueError(f"Unknown backend {backend!r}; choose one of {BACKENDS}")
