"""Face-mesh landmarks (MediaPipe Face Landmarker) and the scalar liveness cues.

`signals_from_landmarks` is pure numpy and works on any (N>=468, 2) array of
pixel coordinates in MediaPipe's face-mesh topology, so it is unit-testable
without the model.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from .liveness import FaceSignals

NOSE_TIP = 1
CHIN = 152
CHEEK_IMG_LEFT, CHEEK_IMG_RIGHT = 234, 454
EYE_OUTER_IMG_LEFT, EYE_OUTER_IMG_RIGHT = 33, 263
MOUTH_IMG_LEFT, MOUTH_IMG_RIGHT = 61, 291
# Six-point eye contours (p1..p6) for the eye aspect ratio.
EYE_IMG_LEFT = (33, 160, 158, 133, 153, 144)
EYE_IMG_RIGHT = (362, 385, 387, 263, 373, 380)

DEFAULT_MODEL = Path(__file__).resolve().parent.parent / ".cache" / "models" / "face_landmarker.task"


def _eye_aspect_ratio(points: np.ndarray, idx: tuple[int, ...]) -> float:
    p1, p2, p3, p4, p5, p6 = (points[i] for i in idx)
    horizontal = float(np.linalg.norm(p1 - p4))
    if horizontal < 1e-6:
        return 0.0
    return float((np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5)) / (2.0 * horizontal))


def signals_from_landmarks(points: np.ndarray) -> FaceSignals:
    """Roll-normalised yaw/pitch ratios, eye aspect ratio and mouth width ratio."""
    pts = np.asarray(points, dtype=np.float64)[:, :2]
    if pts.shape[0] < 468:
        raise ValueError("Expected face-mesh landmarks (>= 468 points)")
    eye_l, eye_r = pts[EYE_OUTER_IMG_LEFT], pts[EYE_OUTER_IMG_RIGHT]
    inter_ocular = float(np.linalg.norm(eye_r - eye_l))
    if inter_ocular < 1e-6:
        raise ValueError("Degenerate landmarks")
    # Undo in-plane roll so that the eye line is horizontal.
    angle = np.arctan2(eye_r[1] - eye_l[1], eye_r[0] - eye_l[0])
    c, s = np.cos(-angle), np.sin(-angle)
    centre = (eye_l + eye_r) / 2.0
    rot = (pts - centre) @ np.array([[c, s], [-s, c]])

    left_x, right_x = rot[CHEEK_IMG_LEFT, 0], rot[CHEEK_IMG_RIGHT, 0]
    width = right_x - left_x
    yaw = 2.0 * (rot[NOSE_TIP, 0] - left_x) / width - 1.0 if abs(width) > 1e-6 else 0.0
    chin_y = rot[CHIN, 1]  # eye line is y = 0 after centring
    pitch = rot[NOSE_TIP, 1] / chin_y if abs(chin_y) > 1e-6 else 0.0
    ear = (_eye_aspect_ratio(pts, EYE_IMG_LEFT) + _eye_aspect_ratio(pts, EYE_IMG_RIGHT)) / 2.0
    mouth = float(np.linalg.norm(pts[MOUTH_IMG_RIGHT] - pts[MOUTH_IMG_LEFT])) / inter_ocular
    return FaceSignals(yaw=float(yaw), pitch=float(pitch), ear=float(ear), mouth=float(mouth))


class FaceMeshLandmarker:
    """Thin wrapper over MediaPipe Tasks FaceLandmarker (IMAGE mode, CPU)."""

    def __init__(self, model_path: str | os.PathLike | None = None, max_faces: int = 2):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        path = Path(model_path or os.getenv("FACE_LANDMARKER_MODEL", DEFAULT_MODEL))
        if not path.is_file():
            raise FileNotFoundError(f"Face landmarker model not found at {path}. See models/README.md.")
        self._mp = mp
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(path), delegate=BaseOptions.Delegate.CPU),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=max_faces,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self.model_path = path

    def detect(self, rgb: np.ndarray) -> list[np.ndarray]:
        """Return one (478, 2) pixel-coordinate array per detected face."""
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb, dtype=np.uint8))
        result = self._landmarker.detect(image)
        h, w = rgb.shape[:2]
        faces = []
        for face in result.face_landmarks or []:
            faces.append(np.array([[lm.x * w, lm.y * h] for lm in face], dtype=np.float32))
        return faces

    def close(self) -> None:
        self._landmarker.close()
