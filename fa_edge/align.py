"""Backend-independent preprocessing: eye alignment, quality gate, FaceNet input."""

from __future__ import annotations

import os
from typing import Any

import cv2
import numpy as np

IMAGE_SIZE = 160
MIN_FACE_SIZE = int(os.getenv("MIN_FACE_SIZE", "80"))
MIN_MTCNN_CONFIDENCE = float(os.getenv("MIN_MTCNN_CONFIDENCE", "0.90"))
MIN_BRIGHTNESS = float(os.getenv("MIN_BRIGHTNESS", "45"))
MAX_BRIGHTNESS = float(os.getenv("MAX_BRIGHTNESS", "210"))
MIN_BLUR_VARIANCE = float(os.getenv("MIN_BLUR_VARIANCE", "70"))


def align_from_eyes(rgb: np.ndarray, landmarks5: np.ndarray, size: int = IMAGE_SIZE) -> np.ndarray:
    """Similarity-warp so the eyes land at fixed positions in a size x size crop."""
    left_eye, right_eye = landmarks5[0], landmarks5[1]
    dx = float(right_eye[0] - left_eye[0])
    dy = float(right_eye[1] - left_eye[1])
    eye_distance = float(np.hypot(dx, dy))
    if eye_distance < 1.0:
        raise ValueError("Eye landmarks are too close for reliable alignment")
    angle = float(np.degrees(np.arctan2(dy, dx)))
    scale = (0.65 * size - 0.35 * size) / eye_distance
    eye_center = (float(left_eye[0] + right_eye[0]) / 2.0, float(left_eye[1] + right_eye[1]) / 2.0)
    matrix = cv2.getRotationMatrix2D(eye_center, angle, scale)
    matrix[0, 2] += 0.5 * size - eye_center[0]
    matrix[1, 2] += 0.35 * size - eye_center[1]
    return cv2.warpAffine(np.ascontiguousarray(rgb), matrix, (size, size),
                          flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)


def check_face_quality(aligned: np.ndarray, box: np.ndarray, confidence: float) -> dict[str, Any]:
    width = max(0.0, float(box[2] - box[0]))
    height = max(0.0, float(box[3] - box[1]))
    if confidence < MIN_MTCNN_CONFIDENCE:
        return {"ok": False, "reason": "LOW_CONFIDENCE", "message": "Face detection confidence is too low. Face the camera directly."}
    if min(width, height) < MIN_FACE_SIZE:
        return {"ok": False, "reason": "FACE_TOO_SMALL", "message": "Move closer to the camera so your face appears larger."}
    gray = cv2.cvtColor(aligned, cv2.COLOR_RGB2GRAY)
    brightness = float(np.mean(gray))
    if brightness < MIN_BRIGHTNESS:
        return {"ok": False, "reason": "TOO_DARK", "message": "The image is too dark. Improve front lighting."}
    if brightness > MAX_BRIGHTNESS:
        return {"ok": False, "reason": "TOO_BRIGHT", "message": "The image is too bright. Reduce glare or backlighting."}
    blur_variance = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if blur_variance < MIN_BLUR_VARIANCE:
        return {"ok": False, "reason": "BLURRED", "message": "The face is blurred. Hold still and let the camera focus."}
    return {"ok": True, "brightness": round(brightness, 1), "blur_variance": round(blur_variance, 1)}


def facenet_input(aligned: np.ndarray) -> np.ndarray:
    """uint8 HxWx3 RGB -> float32 1x3xHxW in [-1, 1] (matches the original notebook)."""
    pixels = aligned.astype(np.float32) / 255.0
    return ((pixels - 0.5) / 0.5).transpose(2, 0, 1)[None].copy()


def l2_normalize(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float32).reshape(-1)
    if vector.shape != (512,) or not np.isfinite(vector).all():
        raise ValueError("FaceNet produced an invalid embedding")
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-12:
        raise ValueError("FaceNet produced a zero-length embedding")
    return vector / norm
