"""Enroll one face identity from a consented video into the local FaceNet gallery."""

from __future__ import annotations

import argparse
import json
import os
import pickle
import shutil
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from face_recognition import (
    _align_from_eyes,
    check_face_quality,
    extract_embedding,
    load_face_models,
    load_gallery,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("video", type=Path)
    parser.add_argument("identity")
    parser.add_argument("--gallery", type=Path, default=Path("models/student_database.pkl"))
    parser.add_argument("--frames-dir", type=Path, default=Path("data/enrollment_frames"))
    parser.add_argument("--reference-dir", type=Path, default=Path("models/reference_faces"))
    parser.add_argument("--sample-seconds", type=float, default=0.33)
    parser.add_argument("--max-dimension", type=int, default=960)
    parser.add_argument("--min-frames", type=int, default=8)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--allow-existing-match", action="store_true")
    return parser.parse_args()


def normalized(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vector))
    if vector.shape != (512,) or not np.isfinite(vector).all() or norm <= 1e-12:
        raise ValueError("Invalid 512-dimensional embedding")
    return vector / norm


def resized_frame(frame: np.ndarray, max_dimension: int) -> np.ndarray:
    height, width = frame.shape[:2]
    scale = min(1.0, max_dimension / max(height, width))
    if scale == 1.0:
        return frame
    return cv2.resize(frame, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)


def pose_metrics(landmarks: np.ndarray) -> dict[str, float]:
    left_eye, right_eye, nose, left_mouth, right_mouth = landmarks
    eye_distance = float(np.linalg.norm(right_eye - left_eye))
    if eye_distance < 1:
        raise ValueError("Eye landmarks are too close")
    eye_center_x = float((left_eye[0] + right_eye[0]) / 2)
    mouth_center_x = float((left_mouth[0] + right_mouth[0]) / 2)
    return {
        "eye_tilt": abs(float(right_eye[1] - left_eye[1])) / eye_distance,
        "nose_offset": abs(float(nose[0]) - eye_center_x) / eye_distance,
        "mouth_offset": abs(float(nose[0]) - mouth_center_x) / eye_distance,
        "symmetry": abs(float(np.linalg.norm(nose - left_eye) - np.linalg.norm(nose - right_eye))) / eye_distance,
    }


def main() -> None:
    args = parse_args()
    video = args.video.resolve()
    gallery_path = args.gallery.resolve()
    if not video.is_file():
        raise FileNotFoundError(video)
    identity = str(args.identity).strip()
    if not identity or any(character in identity for character in "/\\"):
        raise ValueError("Identity must be a non-empty filename-safe label")

    raw_gallery: dict[str, np.ndarray]
    with gallery_path.open("rb") as handle:
        raw_gallery = pickle.load(handle)
    existing_gallery = load_gallery(gallery_path)
    mtcnn, facenet, device = load_face_models()

    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise RuntimeError(f"OpenCV could not open {video}")
    orientation = float(capture.get(cv2.CAP_PROP_ORIENTATION_META) or 0) if hasattr(cv2, "CAP_PROP_ORIENTATION_META") else 0.0
    if hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
        capture.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0)
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if fps <= 0 or total_frames <= 0:
        raise RuntimeError("Video metadata is invalid")
    sample_every = max(1, round(fps * args.sample_seconds))

    accepted: list[dict] = []
    rejection_counts: dict[str, int] = {}

    def reject(reason: str) -> None:
        rejection_counts[reason] = rejection_counts.get(reason, 0) + 1

    frame_index = -1
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frame_index += 1
            if frame_index % sample_every:
                continue
            frame = resized_frame(frame, args.max_dimension)
            image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            boxes, probabilities, landmarks = mtcnn.detect(image, landmarks=True)
            if boxes is None or probabilities is None or landmarks is None:
                reject("NO_FACE")
                continue
            if len(boxes) != 1:
                reject("MULTIPLE_FACES")
                continue
            confidence = float(probabilities[0])
            if confidence < 0.97:
                reject("LOW_CONFIDENCE")
                continue
            metrics = pose_metrics(np.asarray(landmarks[0], dtype=np.float32))
            if metrics["eye_tilt"] > 0.10:
                reject("HEAD_TILT")
                continue
            if metrics["nose_offset"] > 0.18 or metrics["mouth_offset"] > 0.20 or metrics["symmetry"] > 0.22:
                reject("NOT_FRONTAL")
                continue
            aligned = _align_from_eyes(image, np.asarray(landmarks[0], dtype=np.float32))
            quality = check_face_quality(aligned, np.asarray(boxes[0], dtype=np.float32), confidence)
            if not quality["ok"]:
                reject(str(quality["reason"]))
                continue
            embedding = extract_embedding(aligned, facenet, device)
            pose_penalty = sum(metrics.values())
            score = (
                confidence * 4
                + min(float(quality["blur_variance"]), 500) / 1000
                - pose_penalty * 2
            )
            accepted.append({
                "frame_index": frame_index,
                "timestamp_seconds": round(frame_index / fps, 3),
                "confidence": round(confidence, 5),
                "brightness": quality["brightness"],
                "blur_variance": quality["blur_variance"],
                "pose": {key: round(value, 4) for key, value in metrics.items()},
                "score": round(score, 5),
                "aligned": aligned,
                "embedding": embedding,
            })
    finally:
        capture.release()

    if len(accepted) < args.min_frames:
        raise RuntimeError(
            f"Only {len(accepted)} quality frontal frames passed; need at least {args.min_frames}. "
            f"Rejections: {rejection_counts}"
        )

    matrix = np.stack([item["embedding"] for item in accepted]).astype(np.float32)
    initial = normalized(matrix.mean(axis=0))
    similarities = matrix @ initial
    median = float(np.median(similarities))
    mad = float(np.median(np.abs(similarities - median)))
    cutoff = max(0.70, median - max(0.03, 2.5 * mad))
    keep = similarities >= cutoff
    retained = [item for item, include in zip(accepted, keep) if bool(include)]
    if len(retained) < args.min_frames:
        raise RuntimeError(
            f"Only {len(retained)} internally consistent frames remained after outlier filtering; "
            f"need at least {args.min_frames}."
        )
    prototype = normalized(np.stack([item["embedding"] for item in retained]).mean(axis=0))
    retained_similarities = np.asarray([float(item["embedding"] @ prototype) for item in retained])

    existing_matches = sorted(
        ((name, float(vector @ prototype)) for name, vector in existing_gallery.items() if name != identity),
        key=lambda item: item[1],
        reverse=True,
    )
    closest_name, closest_similarity = existing_matches[0] if existing_matches else (None, -1.0)
    if closest_similarity >= 0.82 and not args.allow_existing_match:
        raise RuntimeError(
            f"Enrollment is too similar to existing identity {closest_name!r} "
            f"({closest_similarity:.4f}); refusing to create an ambiguous duplicate."
        )

    best = max(retained, key=lambda item: item["score"])
    run_name = datetime.now().strftime("%Y%m%d-%H%M%S")
    output_dir = args.frames_dir.resolve() / identity / run_name
    report = {
        "identity": identity,
        "source_video": str(video),
        "fps": fps,
        "total_video_frames": total_frames,
        "orientation_degrees": orientation,
        "sample_every_frames": sample_every,
        "sampled_frames": (total_frames + sample_every - 1) // sample_every,
        "quality_accepted": len(accepted),
        "retained_after_outlier_filter": len(retained),
        "embedding_similarity": {
            "minimum": round(float(retained_similarities.min()), 4),
            "mean": round(float(retained_similarities.mean()), 4),
            "maximum": round(float(retained_similarities.max()), 4),
            "outlier_cutoff": round(cutoff, 4),
        },
        "closest_existing_identity": closest_name,
        "closest_existing_similarity": round(closest_similarity, 4),
        "best_reference_frame": best["frame_index"],
        "rejections": rejection_counts,
        "dry_run": bool(args.dry_run),
    }
    print(json.dumps(report, ensure_ascii=True, indent=2))
    if args.dry_run:
        return

    output_dir.mkdir(parents=True, exist_ok=False)
    for index, item in enumerate(retained, start=1):
        item["aligned"].save(
            output_dir / f"accepted_{index:03d}_frame_{item['frame_index']:06d}.png",
            "PNG",
        )
    with (output_dir / "enrollment_report.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)

    args.reference_dir.mkdir(parents=True, exist_ok=True)
    reference_path = args.reference_dir.resolve() / f"{identity.lower()}.png"
    best["aligned"].save(reference_path, "PNG")

    backup_path = gallery_path.with_name(f"{gallery_path.stem}.before_{identity.lower()}{gallery_path.suffix}")
    if not backup_path.exists():
        shutil.copy2(gallery_path, backup_path)
    raw_gallery[identity] = prototype
    temporary = gallery_path.with_suffix(gallery_path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        pickle.dump(raw_gallery, handle, protocol=pickle.HIGHEST_PROTOCOL)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, gallery_path)
    print("Updated gallery successfully.")
    print(f"Reference portrait filename: {reference_path.name}")
    print(f"Enrollment run: {output_dir.name}")


if __name__ == "__main__":
    main()
