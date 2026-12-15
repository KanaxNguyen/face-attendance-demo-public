"""One frame -> FrameObservation: the exact server-side path used by /api/checkin/frame."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from .align import align_from_eyes, check_face_quality
from .landmarks import signals_from_landmarks
from .liveness import FrameObservation


def _match(embedding: np.ndarray, names: list[str], matrix: np.ndarray, threshold: float, margin: float):
    sims = matrix @ embedding
    order = np.argsort(-sims)[:2]
    top1 = float(sims[order[0]])
    top2 = float(sims[order[1]]) if len(order) > 1 else -1.0
    recognized = top1 >= threshold and (top1 - top2) >= margin
    return (names[order[0]] if recognized else None), sims


class GalleryIndex:
    """Gallery as one normalised matrix so matching is a single mat-vec product."""

    def __init__(self, gallery: dict[str, np.ndarray]):
        self.names = list(gallery)
        self.matrix = np.stack([gallery[n] for n in self.names]).astype(np.float32) if gallery else np.zeros((0, 512), np.float32)
        self.position = {n: i for i, n in enumerate(self.names)}


def observe_frame(rgb: np.ndarray, pipeline, landmarker, index: GalleryIndex, threshold: float, margin: float,
                  own_identity: str | None, timings: dict[str, float] | None = None) -> FrameObservation:
    """Detector + quality + FaceNet + face-mesh on one in-memory frame. Nothing is stored.

    If ``timings`` is given, per-stage wall times (ms) are written into it.
    """
    t = time.perf_counter
    t0 = t()
    boxes, probs, landmarks5 = pipeline.detect(rgb)
    t1 = t()
    if timings is not None:
        timings["detect"] = (t1 - t0) * 1e3
    if boxes is None or len(boxes) != 1:
        return FrameObservation(face_count=0 if boxes is None else len(boxes))
    aligned = align_from_eyes(rgb, landmarks5[0])
    quality = check_face_quality(aligned, boxes[0], float(probs[0]))
    t2 = t()
    meshes = landmarker.detect(rgb)
    t3 = t()
    if timings is not None:
        timings["align_quality"] = (t2 - t1) * 1e3
        timings["landmarks"] = (t3 - t2) * 1e3
    if len(meshes) != 1:
        return FrameObservation(face_count=len(meshes))
    signals = signals_from_landmarks(meshes[0])
    t4 = t()
    embedding = pipeline.embed(aligned)
    t5 = t()
    if len(index.names) == 0:
        best, sims = None, np.zeros(0)
    else:
        best, sims = _match(embedding, index.names, index.matrix, threshold, margin)
    own = index.position.get(own_identity) if own_identity else None
    t6 = t()
    if timings is not None:
        timings["signals"] = (t4 - t3) * 1e3
        timings["embed"] = (t5 - t4) * 1e3
        timings["match"] = (t6 - t5) * 1e3
    return FrameObservation(
        face_count=1, signals=signals, embedding=embedding,
        identity_match=best is not None and best == own_identity,
        other_identity=best is not None and best != own_identity,
        similarity=float(sims[own]) if own is not None else None,
        quality_ok=bool(quality["ok"]),
    )


def describe(obs: FrameObservation) -> dict[str, Any]:
    s = obs.signals
    return {"faces": obs.face_count, "match": obs.identity_match, "other": obs.other_identity,
            "sim": None if obs.similarity is None else round(obs.similarity, 3),
            "yaw": None if s is None else round(s.yaw, 3), "pitch": None if s is None else round(s.pitch, 3),
            "ear": None if s is None else round(s.ear, 3), "mouth": None if s is None else round(s.mouth, 3)}
