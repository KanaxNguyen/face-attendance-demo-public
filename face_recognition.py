"""Face detection, preprocessing, embedding, and open-set matching helpers.

The neural networks come from a swappable backend (``fa_edge.pipelines``:
PyTorch FP32, ONNX FP32 or ONNX INT8); alignment, quality checks and matching
are shared numpy code.
"""

from __future__ import annotations

import os
import pickle
from pathlib import Path
from typing import Any

import numpy as np

from fa_edge.align import align_from_eyes, check_face_quality
from fa_edge.pipelines import FacePipeline

SIMILARITY_MARGIN = float(os.getenv("SIMILARITY_MARGIN", "0.05"))


def load_gallery(path: str | Path) -> dict[str, np.ndarray]:
    """Load and validate the trusted, locally generated embedding gallery."""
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
    """Load and validate the trusted similarity threshold."""
    path = Path(path).resolve()
    if path.name != "optimal_threshold.pkl" or path.parent.name != "models":
        raise ValueError("Threshold must be the bundled models/optimal_threshold.pkl artifact")
    with path.open("rb") as handle:
        raw_threshold = pickle.load(handle)  # Trusted project artifact only.
    threshold = float(raw_threshold)
    if not np.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError("Similarity threshold must be finite and between 0 and 1")
    return threshold


def find_top_matches(embedding: np.ndarray, gallery: dict[str, np.ndarray], limit: int = 2) -> list[dict[str, Any]]:
    """Return the highest cosine-similarity gallery matches without exposing vectors."""
    if not gallery:
        return []
    names = list(gallery)
    sims = np.stack([gallery[n] for n in names]) @ embedding
    order = np.argsort(-sims)[:limit]
    return [{"name": names[i], "similarity": float(sims[i])} for i in order]


def analyze_face(rgb: np.ndarray, pipeline: FacePipeline) -> dict[str, Any]:
    """Detect exactly one face, align it, gate quality, embed. Embedding stays server-side."""
    boxes, probs, landmarks = pipeline.detect(rgb)
    if boxes is None or len(boxes) == 0:
        return {"status": "NO_FACE", "face_count": 0, "message": "No face detected. Look toward the camera."}
    if len(boxes) != 1:
        return {"status": "MULTIPLE_FACES", "face_count": len(boxes), "message": "More than one face detected. Keep only one person in frame."}
    aligned = align_from_eyes(rgb, landmarks[0])
    quality = check_face_quality(aligned, boxes[0], float(probs[0]))
    return {"status": "OK", "face_count": 1, "box": boxes[0], "quality": quality, "embedding": pipeline.embed(aligned)}


def match_embedding(embedding: np.ndarray, gallery: dict[str, np.ndarray], threshold: float,
                    similarity_margin: float = SIMILARITY_MARGIN) -> dict[str, Any]:
    matches = find_top_matches(embedding, gallery, limit=2)
    if not matches:
        return {"status": "UNKNOWN", "student_name": "Unknown", "similarity": None}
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
        return {"status": "RECOGNIZED", "student_name": top1["name"],
                "message": "Identity matched. Hold steady for confirmation.", **common}
    return {"status": "UNKNOWN", "student_name": "Unknown",
            "message": "Identity is not enrolled or the match is ambiguous.", **common}


def recognize_face(rgb: np.ndarray, pipeline: FacePipeline, gallery: dict[str, np.ndarray], threshold: float,
                   similarity_margin: float = SIMILARITY_MARGIN) -> dict[str, Any]:
    """Run the complete open-set recognition pipeline for one browser frame."""
    try:
        face = analyze_face(rgb, pipeline)
        if face["status"] != "OK":
            face.pop("face_count", None)
            return face
        if not face["quality"]["ok"]:
            return {"status": "LOW_QUALITY", "quality_reason": face["quality"]["reason"], "message": face["quality"]["message"]}
        return match_embedding(face["embedding"], gallery, threshold, similarity_margin)
    except Exception as exc:
        return {"status": "ERROR", "message": f"Recognition failed: {exc}"}
