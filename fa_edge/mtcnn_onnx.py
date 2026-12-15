"""MTCNN cascade in numpy + ONNX Runtime (no PyTorch at inference time).

Ported from facenet_pytorch.models.utils.detect_face (MIT licence) with the
same thresholds, pyramid factor and NMS rules. Resampling uses OpenCV
INTER_AREA instead of torch `interpolate(mode="area")`, so boxes can differ by
a pixel or so; the benchmark reports the resulting accuracy on LFW.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def _session(path: Path, threads: int):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


def _nms(boxes: np.ndarray, scores: np.ndarray, threshold: float, method: str = "Union") -> np.ndarray:
    if boxes.size == 0:
        return np.empty((0,), dtype=np.int64)
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    area = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = np.argsort(scores, kind="stable")
    keep = []
    while order.size > 0:
        i = order[-1]
        keep.append(i)
        rest = order[:-1]
        w = np.maximum(0.0, np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest]) + 1)
        h = np.maximum(0.0, np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest]) + 1)
        inter = w * h
        overlap = inter / np.minimum(area[i], area[rest]) if method == "Min" else inter / (area[i] + area[rest] - inter)
        order = rest[overlap <= threshold]
    return np.asarray(keep, dtype=np.int64)


def _nms_torchvision_like(boxes: np.ndarray, scores: np.ndarray, threshold: float) -> np.ndarray:
    """IoU NMS without the +1 pixel convention (torchvision.ops.nms semantics)."""
    if boxes.size == 0:
        return np.empty((0,), dtype=np.int64)
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    area = (x2 - x1) * (y2 - y1)
    order = np.argsort(-scores, kind="stable")
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        rest = order[1:]
        w = np.maximum(0.0, np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest]))
        h = np.maximum(0.0, np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest]))
        inter = w * h
        iou = inter / np.maximum(area[i] + area[rest] - inter, 1e-12)
        order = rest[iou <= threshold]
    return np.asarray(keep, dtype=np.int64)


def _rerec(boxes: np.ndarray) -> np.ndarray:
    h = boxes[:, 3] - boxes[:, 1]
    w = boxes[:, 2] - boxes[:, 0]
    side = np.maximum(w, h)
    boxes[:, 0] = boxes[:, 0] + w * 0.5 - side * 0.5
    boxes[:, 1] = boxes[:, 1] + h * 0.5 - side * 0.5
    boxes[:, 2] = boxes[:, 0] + side
    boxes[:, 3] = boxes[:, 1] + side
    return boxes


def _bbreg(boxes: np.ndarray, reg: np.ndarray) -> np.ndarray:
    w = boxes[:, 2] - boxes[:, 0] + 1
    h = boxes[:, 3] - boxes[:, 1] + 1
    boxes[:, 0] += reg[:, 0] * w
    boxes[:, 1] += reg[:, 1] * h
    boxes[:, 2] += reg[:, 2] * w
    boxes[:, 3] += reg[:, 3] * h
    return boxes


def _pad(boxes: np.ndarray, w: int, h: int):
    b = np.trunc(boxes[:, :4]).astype(np.int64)
    x, y, ex, ey = b[:, 0].copy(), b[:, 1].copy(), b[:, 2].copy(), b[:, 3].copy()
    x[x < 1] = 1
    y[y < 1] = 1
    ex[ex > w] = w
    ey[ey > h] = h
    return y, ey, x, ex


def _crops(img: np.ndarray, boxes: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    h, w = img.shape[:2]
    y, ey, x, ex = _pad(boxes, w, h)
    data, valid = [], []
    for k in range(len(y)):
        if ey[k] > (y[k] - 1) and ex[k] > (x[k] - 1):
            crop = img[y[k] - 1:ey[k], x[k] - 1:ex[k]]
            data.append(cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA))
            valid.append(k)
    if not data:
        return np.empty((0, 3, size, size), np.float32), np.empty((0,), np.int64)
    batch = (np.stack(data).astype(np.float32) - 127.5) * 0.0078125
    return batch.transpose(0, 3, 1, 2).copy(), np.asarray(valid, dtype=np.int64)


class OnnxMTCNN:
    def __init__(self, model_dir: Path, suffix: str = "", threads: int = 2,
                 min_face_size: int = 20, thresholds=(0.6, 0.7, 0.7), factor: float = 0.709):
        self.pnet = _session(model_dir / f"pnet{suffix}.onnx", threads)
        self.rnet = _session(model_dir / f"rnet{suffix}.onnx", threads)
        self.onet = _session(model_dir / f"onet{suffix}.onnx", threads)
        self.min_face_size, self.thresholds, self.factor = min_face_size, thresholds, factor

    def detect(self, rgb: np.ndarray):
        """Return (boxes Nx4, probs N, landmarks Nx5x2) sorted by box area, or (None, None, None)."""
        img = np.ascontiguousarray(rgb)
        h, w = img.shape[:2]
        m = 12.0 / self.min_face_size
        minl = min(h, w) * m
        scales, scale = [], m
        while minl >= 12:
            scales.append(scale)
            scale *= self.factor
            minl *= self.factor

        stage1 = []
        imgf = img.astype(np.float32)
        for scale in scales:
            hs, ws = int(h * scale + 1), int(w * scale + 1)
            data = (cv2.resize(imgf, (ws, hs), interpolation=cv2.INTER_AREA) - 127.5) * 0.0078125
            reg, probs = self.pnet.run(None, {"input": data.transpose(2, 0, 1)[None].copy()})
            prob = probs[0, 1]
            ys, xs = np.nonzero(prob >= self.thresholds[0])
            if ys.size == 0:
                continue
            score = prob[ys, xs]
            r = reg[0][:, ys, xs].T
            bb = np.stack([xs, ys], axis=1).astype(np.float32)
            q1 = np.floor((2 * bb + 1) / scale)
            q2 = np.floor((2 * bb + 12) / scale)
            boxes = np.concatenate([q1, q2, score[:, None], r], axis=1)
            keep = _nms_torchvision_like(boxes[:, :4], boxes[:, 4], 0.5)
            stage1.append(boxes[keep])
        if not stage1:
            return None, None, None
        boxes = np.concatenate(stage1, axis=0)
        boxes = boxes[_nms_torchvision_like(boxes[:, :4], boxes[:, 4], 0.7)]
        regw, regh = boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]
        boxes = np.stack([
            boxes[:, 0] + boxes[:, 5] * regw, boxes[:, 1] + boxes[:, 6] * regh,
            boxes[:, 2] + boxes[:, 7] * regw, boxes[:, 3] + boxes[:, 8] * regh, boxes[:, 4],
        ], axis=1)
        boxes = _rerec(boxes)

        data, valid = _crops(img, boxes, 24)
        if len(valid) == 0:
            return None, None, None
        boxes = boxes[valid]
        reg, probs = self.rnet.run(None, {"input": data})
        score = probs[:, 1]
        ipass = score > self.thresholds[1]
        boxes = np.concatenate([boxes[ipass, :4], score[ipass, None]], axis=1)
        mv = reg[ipass]
        keep = _nms_torchvision_like(boxes[:, :4], boxes[:, 4], 0.7)
        boxes, mv = boxes[keep], mv[keep]
        if len(boxes) == 0:
            return None, None, None
        boxes = _rerec(_bbreg(boxes, mv))

        data, valid = _crops(img, boxes, 48)
        if len(valid) == 0:
            return None, None, None
        boxes = boxes[valid]
        reg, points, probs = self.onet.run(None, {"input": data})
        score = probs[:, 1]
        ipass = score > self.thresholds[2]
        boxes = np.concatenate([boxes[ipass, :4], score[ipass, None]], axis=1)
        mv, points = reg[ipass], points[ipass]
        if len(boxes) == 0:
            return None, None, None
        wi = boxes[:, 2] - boxes[:, 0] + 1
        hi = boxes[:, 3] - boxes[:, 1] + 1
        px = wi[:, None] * points[:, :5] + boxes[:, 0:1] - 1
        py = hi[:, None] * points[:, 5:10] + boxes[:, 1:2] - 1
        landmarks = np.stack([px, py], axis=2)
        boxes = _bbreg(boxes, mv)
        keep = _nms(boxes[:, :4], boxes[:, 4], 0.7, "Min")
        boxes, landmarks = boxes[keep], landmarks[keep]
        order = np.argsort((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))[::-1]
        boxes, landmarks = boxes[order], landmarks[order]
        return boxes[:, :4], boxes[:, 4], landmarks
