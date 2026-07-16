"""Face detection, preprocessing, embedding, and open-set matching helpers."""

from __future__ import annotations

import os
import pickle
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from facenet_pytorch import InceptionResnetV1, MTCNN
from PIL import Image


IMAGE_SIZE = 160
SIMILARITY_MARGIN = float(os.getenv("SIMILARITY_MARGIN", "0.05"))
MIN_FACE_SIZE = int(os.getenv("MIN_FACE_SIZE", "80"))
MIN_MTCNN_CONFIDENCE = float(os.getenv("MIN_MTCNN_CONFIDENCE", "0.90"))
MIN_BRIGHTNESS = float(os.getenv("MIN_BRIGHTNESS", "45"))
MAX_BRIGHTNESS = float(os.getenv("MAX_BRIGHTNESS", "210"))
MIN_BLUR_VARIANCE = float(os.getenv("MIN_BLUR_VARIANCE", "70"))


def load_face_models(device: torch.device | None = None) -> tuple[MTCNN, InceptionResnetV1, torch.device]:
    """Load MTCNN and FaceNet once for reuse by the web application."""
    device = device or torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    mtcnn = MTCNN(
        image_size=IMAGE_SIZE,
        margin=20,
        keep_all=True,
        post_process=False,
        device=device,
    )
    facenet = InceptionResnetV1(pretrained="vggface2").eval().to(device)
    return mtcnn, facenet, device


def load_gallery(path: str | Path) -> dict[str, np.ndarray]:
    """Load and validate the trusted, bundled embedding gallery."""
    path = Path(path).resolve()
    if path.name != "student_database.pkl" or path.parent.name != "models":
        raise ValueError("Gallery must be the bundled models/student_database.pkl artifact")
    with path.open("rb") as handle:
        raw_gallery = pickle.load(handle)  # Trusted project artifact only.
    if not isinstance(raw_gallery, dict) or not raw_gallery:
        raise ValueError("Gallery must be a non-empty dictionary")

    gallery: dict[str, np.ndarray] = {}
    for raw_name, raw_vector in raw_gallery.items():
        name = str(raw_name)
        vector = np.asarray(raw_vector, dtype=np.float32).reshape(-1)
        if not name or vector.shape != (512,):
            raise ValueError("Every gallery entry needs a name and one 512-dimensional vector")
        if not np.isfinite(vector).all():
            raise ValueError(f"Gallery vector for {name!r} contains NaN or Inf")
        norm = float(np.linalg.norm(vector))
        if norm <= 1e-12:
            raise ValueError(f"Gallery vector for {name!r} has zero length")
        gallery[name] = vector / norm
    return gallery


def load_threshold(path: str | Path) -> float:
    """Load and validate the trusted, bundled similarity threshold."""
    path = Path(path).resolve()
    if path.name != "optimal_threshold.pkl" or path.parent.name != "models":
        raise ValueError("Threshold must be the bundled models/optimal_threshold.pkl artifact")
    with path.open("rb") as handle:
        raw_threshold = pickle.load(handle)  # Trusted project artifact only.
    threshold = float(raw_threshold)
    if not np.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError("Similarity threshold must be finite and between 0 and 1")
    return threshold


def _align_from_eyes(image: Image.Image, landmarks: np.ndarray) -> Image.Image:
    """Reproduce the notebook's eye-based affine alignment at 160x160."""
    left_eye, right_eye = landmarks[0], landmarks[1]
    dx = float(right_eye[0] - left_eye[0])
    dy = float(right_eye[1] - left_eye[1])
    eye_distance = float(np.hypot(dx, dy))
    if eye_distance < 1.0:
        raise ValueError("Eye landmarks are too close for reliable alignment")

    angle = float(np.degrees(np.arctan2(dy, dx)))
    scale = (0.65 * IMAGE_SIZE - 0.35 * IMAGE_SIZE) / eye_distance
    eye_center = (
        float(left_eye[0] + right_eye[0]) / 2.0,
        float(left_eye[1] + right_eye[1]) / 2.0,
    )
    matrix = cv2.getRotationMatrix2D(eye_center, angle, scale)
    matrix[0, 2] += 0.5 * IMAGE_SIZE - eye_center[0]
    matrix[1, 2] += 0.35 * IMAGE_SIZE - eye_center[1]
    aligned = cv2.warpAffine(
        np.asarray(image),
        matrix,
        (IMAGE_SIZE, IMAGE_SIZE),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    return Image.fromarray(aligned)


def detect_and_align_face(image: Image.Image, mtcnn: MTCNN) -> dict[str, Any]:
    """Require exactly one detected face, then align it using eye landmarks."""
    boxes, probabilities, landmarks = mtcnn.detect(image, landmarks=True)
    if boxes is None or probabilities is None or landmarks is None or len(boxes) == 0:
        return {"status": "NO_FACE", "message": "Không tìm thấy khuôn mặt. Hãy nhìn thẳng vào camera."}
    if len(boxes) != 1:
        return {"status": "MULTIPLE_FACES", "message": "Phát hiện nhiều khuôn mặt. Chỉ để một người trong khung hình."}

    box = np.asarray(boxes[0], dtype=np.float32)
    probability = float(probabilities[0])
    aligned = _align_from_eyes(image, np.asarray(landmarks[0], dtype=np.float32))
    return {
        "status": "OK",
        "aligned_face": aligned,
        "box": box,
        "confidence": probability,
        "landmarks": np.asarray(landmarks[0], dtype=np.float32),
    }


def check_face_quality(aligned_face: Image.Image, box: np.ndarray, confidence: float) -> dict[str, Any]:
    """Check detection confidence, face size, exposure, and sharpness."""
    width = max(0.0, float(box[2] - box[0]))
    height = max(0.0, float(box[3] - box[1]))
    if confidence < MIN_MTCNN_CONFIDENCE:
        return {"ok": False, "reason": "LOW_CONFIDENCE", "message": "Khuôn mặt chưa rõ. Hãy nhìn thẳng vào camera."}
    if min(width, height) < MIN_FACE_SIZE:
        return {"ok": False, "reason": "FACE_TOO_SMALL", "message": "Hãy di chuyển lại gần camera hơn."}

    gray = cv2.cvtColor(np.asarray(aligned_face), cv2.COLOR_RGB2GRAY)
    brightness = float(np.mean(gray))
    if brightness < MIN_BRIGHTNESS:
        return {"ok": False, "reason": "TOO_DARK", "message": "Khung hình quá tối. Hãy tăng ánh sáng phía trước."}
    if brightness > MAX_BRIGHTNESS:
        return {"ok": False, "reason": "TOO_BRIGHT", "message": "Khung hình quá sáng. Hãy giảm chói hoặc ánh sáng ngược."}

    blur_variance = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if blur_variance < MIN_BLUR_VARIANCE:
        return {"ok": False, "reason": "BLURRED", "message": "Khuôn mặt bị nhòe. Hãy giữ yên để camera lấy nét."}
    return {
        "ok": True,
        "brightness": round(brightness, 1),
        "blur_variance": round(blur_variance, 1),
    }


def extract_embedding(aligned_face: Image.Image, facenet: InceptionResnetV1, device: torch.device) -> np.ndarray:
    """Apply notebook-compatible [-1, 1] preprocessing and return a unit vector."""
    pixels = np.asarray(aligned_face, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(pixels).permute(2, 0, 1).unsqueeze(0)
    tensor = ((tensor - 0.5) / 0.5).to(device)
    with torch.inference_mode():
        embedding = facenet(tensor).detach().cpu().numpy().reshape(-1).astype(np.float32)
    if embedding.shape != (512,) or not np.isfinite(embedding).all():
        raise ValueError("FaceNet produced an invalid embedding")
    norm = float(np.linalg.norm(embedding))
    if norm <= 1e-12:
        raise ValueError("FaceNet produced a zero-length embedding")
    return embedding / norm


def find_top_matches(embedding: np.ndarray, gallery: dict[str, np.ndarray], limit: int = 2) -> list[dict[str, Any]]:
    """Return the highest cosine-similarity gallery matches without exposing vectors."""
    matches = [
        {"name": name, "similarity": float(np.dot(embedding, prototype))}
        for name, prototype in gallery.items()
    ]
    return sorted(matches, key=lambda item: item["similarity"], reverse=True)[:limit]


def recognize_face(
    image: Image.Image,
    mtcnn: MTCNN,
    facenet: InceptionResnetV1,
    device: torch.device,
    gallery: dict[str, np.ndarray],
    threshold: float,
    similarity_margin: float = SIMILARITY_MARGIN,
    return_aligned: bool = False,
) -> dict[str, Any]:
    """Run the complete open-set recognition pipeline for a browser frame."""
    try:
        detection = detect_and_align_face(image, mtcnn)
        if detection["status"] != "OK":
            return detection

        quality = check_face_quality(
            detection["aligned_face"], detection["box"], detection["confidence"]
        )
        if not quality["ok"]:
            return {"status": "LOW_QUALITY", "quality_reason": quality["reason"], "message": quality["message"]}

        embedding = extract_embedding(detection["aligned_face"], facenet, device)
        matches = find_top_matches(embedding, gallery, limit=2)
        top1 = matches[0]
        top2_similarity = matches[1]["similarity"] if len(matches) > 1 else -1.0
        margin = top1["similarity"] - top2_similarity
        common = {
            "similarity": round(top1["similarity"], 4),
            "second_similarity": round(top2_similarity, 4),
            "margin": round(margin, 4),
            "threshold": threshold,
            "required_margin": similarity_margin,
        }
        if top1["similarity"] >= threshold and margin >= similarity_margin:
            recognized = {
                "status": "RECOGNIZED",
                "student_name": top1["name"],
                "message": "Khuôn mặt đã khớp. Hãy giữ yên để xác nhận.",
                **common,
            }
            if return_aligned:
                recognized["_aligned_face"] = detection["aligned_face"]
                recognized["_landmarks"] = detection["landmarks"]
            return recognized
        return {
            "status": "UNKNOWN",
            "student_name": "Unknown",
            "message": "Khuôn mặt chưa đủ tin cậy hoặc không có trong gallery.",
            **common,
        }
    except Exception as exc:
        return {"status": "ERROR", "message": f"Không thể nhận diện khuôn mặt: {exc}"}
