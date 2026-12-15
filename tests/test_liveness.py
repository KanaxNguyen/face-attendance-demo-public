import secrets

import numpy as np
import pytest

from fa_edge.liveness import (ALL_CHALLENGES, BLINK, LOOK_UP, SMILE, TURN_LEFT, TURN_RIGHT, ChallengeStore,
                              FaceSignals, FrameObservation, LivenessConfig, LivenessSession, issue_challenges)

NEUTRAL = FaceSignals(yaw=0.0, pitch=0.45, ear=0.30, mouth=1.00)


def emb(seed=0):
    v = np.random.default_rng(seed).normal(size=512).astype(np.float32)
    return v / np.linalg.norm(v)


def obs(signals=NEUTRAL, embedding=None, match=True, other=False, faces=1, sim=0.8):
    return FrameObservation(face_count=faces, signals=signals if faces == 1 else None,
                            embedding=(emb() if embedding is None else embedding) if faces == 1 else None,
                            identity_match=match, other_identity=other, similarity=sim)


def pose(**kw):
    base = dict(yaw=0.0, pitch=0.45, ear=0.30, mouth=1.00)
    base.update(kw)
    return FaceSignals(**base)


ACTION = {
    TURN_LEFT: [pose(yaw=0.5)],
    TURN_RIGHT: [pose(yaw=-0.5)],
    LOOK_UP: [pose(pitch=0.33)],
    SMILE: [pose(mouth=1.2)],
    BLINK: [pose(ear=0.12), pose(ear=0.29)],
}


def session(challenges, now=1000.0, **cfg):
    return LivenessSession(nonce="n", owner="u:1", challenges=list(challenges), issued_at=now, config=LivenessConfig(**cfg))


def run(sess, frames, start=1000.0):
    out = None
    for i, frame in enumerate(frames):
        out = sess.update(frame, now=start + 0.2 * (i + 1))
    return out


def baseline():
    return [obs(), obs()]


# ------------------------------------------------------------------ challenge generation

def test_issue_challenges_count_distinct_and_valid():
    rng = secrets.SystemRandom()
    for _ in range(500):
        items = issue_challenges(rng)
        assert 2 <= len(items) <= 3
        assert len(set(items)) == len(items)
        assert set(items) <= set(ALL_CHALLENGES)


def test_issue_challenges_are_not_constant():
    seen = {tuple(issue_challenges()) for _ in range(200)}
    assert len(seen) > 20


# ------------------------------------------------------------------ happy path per challenge

@pytest.mark.parametrize("name", ALL_CHALLENGES)
def test_each_challenge_passes_with_real_action(name):
    sess = session([name, SMILE if name != SMILE else TURN_LEFT])
    second = sess.challenges[1]
    frames = baseline() + [obs()] + [obs(s) for s in ACTION[name]] + [obs()] + [obs(s) for s in ACTION[second]]
    result = run(sess, frames)
    assert result["status"] == "LIVENESS_PASSED", result
    assert result["similarity"] == pytest.approx(0.8)


def test_turn_direction_matters():
    sess = session([TURN_LEFT, SMILE])
    result = run(sess, baseline() + [obs(pose(yaw=-0.6))] * 5)
    assert result["status"] == "LIVENESS_IN_PROGRESS" and result["challenge"] == TURN_LEFT


def test_order_is_enforced():
    sess = session([SMILE, TURN_LEFT])
    run(sess, baseline() + [obs(pose(yaw=0.6))])  # turn before smile: does not count
    assert sess.index == 0


# ------------------------------------------------------------------ attacks

def test_static_photo_never_passes():
    sess = session([TURN_LEFT, BLINK, SMILE])
    result = run(sess, [obs()] * 80)
    assert result["status"] == "LIVENESS_IN_PROGRESS"
    assert sess.state == "CHALLENGE" and sess.index == 0


def test_static_photo_fails_after_frame_budget():
    sess = session([TURN_LEFT, SMILE], max_frames=20)
    result = run(sess, [obs()] * 21)
    assert result["status"] == "LIVENESS_FAILED" and result["reason"] == "TOO_MANY_FRAMES"


def test_face_swap_mid_sequence_fails():
    sess = session([TURN_LEFT, SMILE])
    result = run(sess, baseline() + [obs(pose(yaw=0.5), embedding=emb(seed=42))])
    assert result["status"] == "LIVENESS_FAILED" and result["reason"] == "FACE_CHANGED"


def test_other_enrolled_student_fails_immediately():
    sess = session([TURN_LEFT, SMILE])
    result = run(sess, [obs(match=False, other=True)])
    assert result["reason"] == "IDENTITY_MISMATCH"


def test_baseline_requires_identity_match():
    sess = session([TURN_LEFT, SMILE])
    run(sess, [obs(match=False)] * 5)
    assert sess.state == "BASELINE"


def test_baseline_requires_frontal_face():
    sess = session([TURN_LEFT, SMILE])
    run(sess, [obs(pose(yaw=0.4))] * 5)
    assert sess.state == "BASELINE"


def test_already_satisfied_action_needs_fresh_movement():
    # Smiling throughout (e.g. a smiling photo) cannot satisfy SMILE without first being neutral.
    smiling = pose(mouth=1.3)
    sess = session([SMILE, TURN_LEFT])
    sess.baseline = [NEUTRAL, NEUTRAL]
    sess.reference, sess.state = emb(), "CHALLENGE"
    result = sess.update(obs(smiling), now=1001)
    assert result["status"] == "LIVENESS_IN_PROGRESS" and sess.index == 0
    sess.update(obs(NEUTRAL), now=1001.2)
    sess.update(obs(smiling), now=1001.4)
    assert sess.index == 1


def test_blink_needs_close_then_open():
    sess = session([BLINK, SMILE])
    run(sess, baseline() + [obs(pose(ear=0.12))] * 4)
    assert sess.index == 0
    sess.update(obs(pose(ear=0.29)), now=1003)
    assert sess.index == 1


def test_multiple_faces_fail():
    sess = session([TURN_LEFT, SMILE])
    result = run(sess, [obs(faces=2)])
    assert result["reason"] == "MULTIPLE_FACES"


def test_face_lost_too_long_fails():
    sess = session([TURN_LEFT, SMILE], max_missing_frames=3)
    result = run(sess, baseline() + [obs(faces=0)] * 4)
    assert result["reason"] == "FACE_LOST"


# ------------------------------------------------------------------ expiry / nonce store

def test_session_expires():
    sess = session([TURN_LEFT, SMILE], ttl_seconds=10)
    assert sess.update(obs(), now=1011)["reason"] == "EXPIRED"


def test_finished_session_cannot_be_reused():
    sess = session([TURN_LEFT, SMILE])
    run(sess, [obs(faces=2)])
    assert sess.update(obs(), now=1001)["reason"] == "SESSION_FINISHED"


class Clock:
    def __init__(self, t=0.0):
        self.t = t

    def __call__(self):
        return self.t


def test_store_issue_get_expire_and_owner_binding():
    clock = Clock(100.0)
    store = ChallengeStore(LivenessConfig(ttl_seconds=30), clock=clock)
    item = store.issue("7:3")
    assert len(item.nonce) >= 32 and 2 <= len(item.challenges) <= 3
    assert store.get(item.nonce, "7:3") == (item, None)
    assert store.get(item.nonce, "8:3") == (None, "INVALID_NONCE")      # other user
    assert store.get("forged", "7:3") == (None, "INVALID_NONCE")
    clock.t = 131.0
    assert store.get(item.nonce, "7:3") == (None, "CHALLENGE_EXPIRED")
    assert len(store) == 0


def test_store_reissue_replaces_previous_nonce_and_discard():
    store = ChallengeStore()
    first = store.issue("1:1")
    second = store.issue("1:1")
    assert first.nonce != second.nonce
    assert store.get(first.nonce, "1:1")[1] == "INVALID_NONCE"
    store.discard(second.nonce)
    assert store.get(second.nonce, "1:1")[1] == "INVALID_NONCE"
