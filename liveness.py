"""Demo active-liveness cues using OpenCV's bundled Haar detectors.

This module intentionally makes no production anti-spoofing claim. It provides a
local challenge/response gate that raises the effort required for a static photo
attack without storing frames or requiring a gesture training dataset.
"""

from __future__ import annotations

import secrets
import shutil
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image


CHALLENGES = {
    "BLINK": {
        "label": "Chớp cả hai mắt",
        "instruction": "Chớp cả hai mắt một lần, sau đó nhìn thẳng camera trong 2 giây.",
        "required_seconds": 2.0,
        "sustain": False,
    },
    "SMILE": {
        "label": "Mỉm cười",
        "instruction": "Mỉm cười rõ và giữ ổn định trong 2 giây.",
        "required_seconds": 2.0,
        "sustain": True,
    },
}


def load_liveness_detectors() -> dict[str, cv2.CascadeClassifier]:
    """Load non-biometric eye and smile classifiers bundled with OpenCV."""
    cascade_dir = Path(cv2.data.haarcascades)
    # OpenCV's Windows file loader may reject Unicode paths. Copy only the two
    # public classifier XMLs to an ASCII temp cache; no camera data is written.
    cache_dir = Path(tempfile.gettempdir()) / "face_attendance_cascades"
    cache_dir.mkdir(parents=True, exist_ok=True)
    filenames = ("haarcascade_eye_tree_eyeglasses.xml", "haarcascade_smile.xml")
    for filename in filenames:
        destination = cache_dir / filename
        if not destination.exists() or destination.stat().st_size == 0:
            shutil.copyfile(cascade_dir / filename, destination)
    detectors = {
        "eyes": cv2.CascadeClassifier(str(cache_dir / filenames[0])),
        "smile": cv2.CascadeClassifier(str(cache_dir / filenames[1])),
    }
    if any(detector.empty() for detector in detectors.values()):
        raise RuntimeError("OpenCV liveness cascade files could not be loaded")
    return detectors


def analyze_liveness_cues(
    aligned_face: Image.Image,
    detectors: dict[str, cv2.CascadeClassifier],
) -> dict[str, Any]:
    """Return privacy-safe expression cues and an internal tiny frame signature."""
    rgb = np.asarray(aligned_face.convert("RGB"), dtype=np.uint8)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.equalizeHist(gray)
    height, width = gray.shape

    upper = gray[: int(height * 0.62), :]
    eye_boxes = detectors["eyes"].detectMultiScale(
        upper, scaleFactor=1.1, minNeighbors=5, minSize=(18, 18), maxSize=(70, 70)
    )
    valid_eyes = [box for box in eye_boxes if box[1] + box[3] / 2 < height * 0.55]

    lower = gray[int(height * 0.42) :, :]
    smile_boxes = detectors["smile"].detectMultiScale(
        lower, scaleFactor=1.35, minNeighbors=18, minSize=(35, 16), maxSize=(145, 80)
    )
    smile_strength = max((box[2] / width for box in smile_boxes), default=0.0)
    signature = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    return {
        "eyes_visible": len(valid_eyes) >= 1,
        "eye_count": min(len(valid_eyes), 2),
        "smile_visible": smile_strength >= 0.34,
        "smile_strength": round(float(smile_strength), 3),
        "_signature": signature,
    }


def observe_frame(state: dict[str, Any], cues: dict[str, Any], baseline: bool) -> None:
    """Update temporal evidence without retaining a camera frame."""
    signature = cues["_signature"]
    previous = state.get("last_signature")
    if previous is not None:
        difference = float(np.mean(np.abs(signature - previous)))
        if difference >= 0.8:
            state["motion_events"] = int(state.get("motion_events", 0)) + 1
    state["last_signature"] = signature
    if baseline:
        if cues["eyes_visible"]:
            state["open_eye_frames"] = int(state.get("open_eye_frames", 0)) + 1
        if not cues["smile_visible"]:
            state["neutral_frames"] = int(state.get("neutral_frames", 0)) + 1


def choose_challenges(_state: dict[str, Any]) -> list[dict[str, Any]]:
    """Require both active cues in a cryptographically randomized order."""
    codes = ["BLINK", "SMILE"]
    if secrets.randbelow(2):
        codes.reverse()
    return [{"code": code, **CHALLENGES[code]} for code in codes]


def evaluate_challenge(
    state: dict[str, Any], cues: dict[str, Any], challenge: dict[str, Any], now: float
) -> dict[str, Any]:
    """Evaluate one cue and confirm it across a two-second observation period."""
    observe_frame(state, cues, baseline=False)
    code = challenge["code"]
    if code == "BLINK":
        gesture_now = int(state.get("open_eye_frames", 0)) >= 1 and not cues["eyes_visible"]
    else:
        gesture_now = int(state.get("neutral_frames", 0)) >= 1 and cues["smile_visible"]

    motion_observed = int(state.get("motion_events", 0)) >= 1
    if gesture_now and motion_observed and state.get("challenge_confirm_started_at") is None:
        state["challenge_confirm_started_at"] = now
        state["challenge_evidence"] = True
    if challenge.get("sustain") and not gesture_now:
        state["challenge_confirm_started_at"] = None
        state["challenge_evidence"] = False

    started_at = state.get("challenge_confirm_started_at")
    elapsed = max(0.0, now - float(started_at)) if started_at is not None else 0.0
    required = float(challenge["required_seconds"])
    return {
        "passed": bool(state.get("challenge_evidence")) and elapsed >= required,
        "confirmation_elapsed": round(min(elapsed, required), 1),
        "required_seconds": required,
        "gesture_detected": bool(state.get("challenge_evidence")),
        "motion_observed": motion_observed,
        "eyes_visible": bool(cues["eyes_visible"]),
        "smile_visible": bool(cues["smile_visible"]),
    }
