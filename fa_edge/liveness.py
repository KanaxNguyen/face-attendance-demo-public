"""Server-side challenge-response liveness.

The server issues a random, short-lived sequence of 2-3 actions bound to one
user and one attendance session. The browser only streams camera frames; every
decision (pose, blink, smile, identity) is taken here, from per-frame
observations computed on the server. Frames are never stored: a session keeps
only scalar baselines and one reference embedding in memory, and it is
discarded when it finishes or expires.

Pose cues are *ratios of 2D landmark positions*. For a real head the nose tip
sits out of the face plane, so turning or tilting the head moves it relative
to the cheeks/eyes/chin. A printed photo or a phone screen is planar: tilting
or rotating it changes the perspective but keeps those ratios almost constant,
so a single static picture cannot complete a turn or look-up challenge.
"""

from __future__ import annotations

import secrets
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np


TURN_LEFT = "TURN_LEFT"
TURN_RIGHT = "TURN_RIGHT"
LOOK_UP = "LOOK_UP"
SMILE = "SMILE"
BLINK = "BLINK"
ALL_CHALLENGES = (TURN_LEFT, TURN_RIGHT, LOOK_UP, SMILE, BLINK)

INSTRUCTIONS = {
    TURN_LEFT: "Turn your head to YOUR left",
    TURN_RIGHT: "Turn your head to YOUR right",
    LOOK_UP: "Tilt your head up (look at the ceiling)",
    SMILE: "Smile broadly",
    BLINK: "Close your eyes for a moment, then open them",
}


@dataclass(frozen=True)
class LivenessConfig:
    ttl_seconds: float = 45.0
    min_challenges: int = 2
    max_challenges: int = 3
    baseline_frames: int = 2
    max_frames: int = 90
    max_missing_frames: int = 8
    frontal_yaw: float = 0.15          # |yaw| below this counts as facing the camera
    turn_yaw: float = 0.35             # |yaw - baseline| needed for a head turn
    look_up_delta: float = 0.08        # baseline pitch ratio - current ratio
    eyes_closed_fraction: float = 0.60 # EAR below this fraction of baseline = closed
    eyes_open_fraction: float = 0.85   # EAR back above this fraction = reopened
    smile_fraction: float = 1.12       # mouth width ratio vs baseline
    continuity_min: float = 0.40       # cosine to the reference embedding on every frame


@dataclass(frozen=True)
class FaceSignals:
    """Scalar landmark cues for one frame (see fa_edge.landmarks)."""

    yaw: float     # ~0 frontal; >0 nose towards image right (subject turned to own left)
    pitch: float   # nose position between eye line (0) and chin (1); smaller = looking up
    ear: float     # mean eye aspect ratio
    mouth: float   # mouth width / inter-ocular distance


@dataclass
class FrameObservation:
    """What the server measured on one frame; built by the app, consumed here."""

    face_count: int
    signals: FaceSignals | None = None
    embedding: np.ndarray | None = None       # unit FaceNet vector of the single face
    identity_match: bool = False              # top-1 is the signed-in student above threshold/margin
    other_identity: bool = False              # confidently a *different* enrolled student
    similarity: float | None = None           # similarity to the signed-in student's prototype
    quality_ok: bool = True


def issue_challenges(rng: secrets.SystemRandom | None = None, config: LivenessConfig = LivenessConfig()) -> list[str]:
    """Random 2-3 distinct challenges in random order, from a CSPRNG."""
    rng = rng or secrets.SystemRandom()
    count = rng.randint(config.min_challenges, config.max_challenges)
    return rng.sample(list(ALL_CHALLENGES), count)


@dataclass
class LivenessSession:
    nonce: str
    owner: str                      # "<user_id>:<attendance_session_id>"
    challenges: list[str]
    issued_at: float
    config: LivenessConfig = field(default_factory=LivenessConfig)
    index: int = 0                  # current challenge
    state: str = "BASELINE"         # BASELINE -> CHALLENGE -> PASSED | FAILED
    frames: int = 0
    missing_streak: int = 0
    baseline: list[FaceSignals] = field(default_factory=list)
    reference: np.ndarray | None = None
    best_similarity: float = -1.0
    armed: bool = False             # current challenge seen "not yet satisfied" since previous step
    eyes_closed_seen: bool = False
    failure_reason: str | None = None

    @property
    def expires_at(self) -> float:
        return self.issued_at + self.config.ttl_seconds

    def expired(self, now: float) -> bool:
        return now >= self.expires_at

    def _base(self) -> FaceSignals:
        arr = np.array([[s.yaw, s.pitch, s.ear, s.mouth] for s in self.baseline], dtype=np.float64)
        yaw, pitch, ear, mouth = np.median(arr, axis=0)
        return FaceSignals(float(yaw), float(pitch), float(ear), float(mouth))

    def _challenge_done(self, name: str, s: FaceSignals) -> bool:
        """True when this frame satisfies the challenge, relative to the user's own baseline."""
        b, c = self._base(), self.config
        if name == TURN_LEFT:
            return (s.yaw - b.yaw) >= c.turn_yaw
        if name == TURN_RIGHT:
            return (b.yaw - s.yaw) >= c.turn_yaw
        if name == LOOK_UP:
            return (b.pitch - s.pitch) >= c.look_up_delta
        if name == SMILE:
            return s.mouth >= b.mouth * c.smile_fraction
        if name == BLINK:
            if s.ear <= b.ear * c.eyes_closed_fraction:
                self.eyes_closed_seen = True
                return False
            if self.eyes_closed_seen and s.ear >= b.ear * c.eyes_open_fraction:
                return True
            return False
        raise ValueError(f"Unknown challenge {name}")

    def _fail(self, reason: str, message: str) -> dict[str, Any]:
        self.state, self.failure_reason = "FAILED", reason
        return {"status": "LIVENESS_FAILED", "reason": reason, "message": message}

    def _progress(self, message: str) -> dict[str, Any]:
        current = self.challenges[self.index] if self.state == "CHALLENGE" else None
        return {
            "status": "LIVENESS_IN_PROGRESS",
            "phase": self.state,
            "challenge": current,
            "instruction": INSTRUCTIONS.get(current or "", "Look straight at the camera"),
            "step": self.index,
            "total_steps": len(self.challenges),
            "message": message,
        }

    def update(self, obs: FrameObservation, now: float | None = None) -> dict[str, Any]:
        now = time.time() if now is None else now
        if self.state in ("PASSED", "FAILED"):
            return {"status": "LIVENESS_FAILED", "reason": "SESSION_FINISHED", "message": "This challenge is finished. Start again."}
        if self.expired(now):
            return self._fail("EXPIRED", "The challenge expired. Start again.")
        self.frames += 1
        if self.frames > self.config.max_frames:
            return self._fail("TOO_MANY_FRAMES", "Too many frames without completing the challenge.")

        if obs.face_count != 1 or obs.signals is None or obs.embedding is None:
            self.missing_streak += 1
            if obs.face_count > 1:
                return self._fail("MULTIPLE_FACES", "More than one face appeared during the challenge.")
            if self.missing_streak > self.config.max_missing_frames:
                return self._fail("FACE_LOST", "Your face left the camera for too long.")
            return self._progress("No usable face. Look toward the camera.")
        self.missing_streak = 0

        if obs.other_identity:
            return self._fail("IDENTITY_MISMATCH", "A different enrolled person was recognised.")
        if self.reference is not None:
            continuity = float(np.dot(self.reference, obs.embedding))
            if continuity < self.config.continuity_min:
                return self._fail("FACE_CHANGED", "The face changed during the challenge.")

        s = obs.signals
        if self.state == "BASELINE":
            if abs(s.yaw) > self.config.frontal_yaw or not obs.quality_ok:
                return self._progress("Face the camera directly.")
            if not obs.identity_match:
                return self._progress("Identity not confirmed yet. Face the camera in good light.")
            self.baseline.append(s)
            if self.reference is None:
                self.reference = obs.embedding.astype(np.float32).copy()
            self.best_similarity = max(self.best_similarity, float(obs.similarity or -1.0))
            if len(self.baseline) >= self.config.baseline_frames:
                # Baseline frames are neutral by definition, so the first action is already armed.
                self.state, self.armed, self.eyes_closed_seen = "CHALLENGE", True, False
            return self._progress("Hold still.")

        if obs.identity_match and obs.similarity is not None:
            self.best_similarity = max(self.best_similarity, float(obs.similarity))
        name = self.challenges[self.index]
        done = self._challenge_done(name, s)
        if not done:
            self.armed = True
            return self._progress(INSTRUCTIONS[name])
        if not self.armed:
            # Already satisfied when this step began (e.g. still smiling): require a fresh action.
            return self._progress("Return to a neutral face, then: " + INSTRUCTIONS[name])
        self.index += 1
        self.armed, self.eyes_closed_seen = False, False
        if self.index >= len(self.challenges):
            self.state = "PASSED"
            return {"status": "LIVENESS_PASSED", "message": "Liveness confirmed.",
                    "similarity": round(self.best_similarity, 4), "frames": self.frames}
        return self._progress("Good. Next: " + INSTRUCTIONS[self.challenges[self.index]])


class ChallengeStore:
    """Thread-safe in-memory nonce store. Nothing is persisted."""

    def __init__(self, config: LivenessConfig = LivenessConfig(), clock=time.time):
        self.config, self._clock = config, clock
        self._lock = threading.Lock()
        self._items: dict[str, LivenessSession] = {}

    def issue(self, owner: str, challenges: list[str] | None = None) -> LivenessSession:
        now = self._clock()
        with self._lock:
            self._purge(now)
            for nonce in [n for n, item in self._items.items() if item.owner == owner]:
                del self._items[nonce]  # one live challenge per user+session
            item = LivenessSession(
                nonce=secrets.token_urlsafe(24), owner=owner,
                challenges=list(challenges or issue_challenges(config=self.config)),
                issued_at=now, config=self.config,
            )
            self._items[item.nonce] = item
            return item

    def get(self, nonce: str, owner: str) -> tuple[LivenessSession | None, str | None]:
        """Return (session, error_status). Owner mismatch is reported like an unknown nonce."""
        now = self._clock()
        with self._lock:
            item = self._items.get(nonce)
            if item is None or not secrets.compare_digest(item.owner, owner):
                return None, "INVALID_NONCE"
            if item.expired(now):
                del self._items[nonce]
                return None, "CHALLENGE_EXPIRED"
            return item, None

    def discard(self, nonce: str) -> None:
        with self._lock:
            self._items.pop(nonce, None)

    def clear(self) -> None:
        with self._lock:
            self._items.clear()

    def _purge(self, now: float) -> None:
        for nonce in [n for n, item in self._items.items() if item.expired(now)]:
            del self._items[nonce]

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)
