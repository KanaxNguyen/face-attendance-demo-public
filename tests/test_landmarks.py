import numpy as np
import pytest

from fa_edge import landmarks as L


def synthetic_face(nose_dx=0.0, nose_dy=0.0, eye_open=1.0, mouth_w=60.0, roll_deg=0.0):
    """Minimal frontal face in face-mesh index space (pixels)."""
    pts = np.zeros((478, 2))
    pts[L.EYE_OUTER_IMG_LEFT] = (70, 100)
    pts[L.EYE_OUTER_IMG_RIGHT] = (130, 100)
    pts[L.CHEEK_IMG_LEFT] = (40, 130)
    pts[L.CHEEK_IMG_RIGHT] = (160, 130)
    pts[L.NOSE_TIP] = (100 + nose_dx, 140 + nose_dy)
    pts[L.CHIN] = (100, 200)
    pts[L.MOUTH_IMG_LEFT] = (100 - mouth_w / 2, 170)
    pts[L.MOUTH_IMG_RIGHT] = (100 + mouth_w / 2, 170)
    for idx, (x0, x1) in ((L.EYE_IMG_LEFT, (70, 90)), (L.EYE_IMG_RIGHT, (110, 130))):
        p1, p2, p3, p4, p5, p6 = idx
        h = 3.0 * eye_open
        pts[p1], pts[p4] = (x0, 100), (x1, 100)
        pts[p2], pts[p3] = (x0 + 7, 100 - h), (x1 - 7, 100 - h)
        pts[p6], pts[p5] = (x0 + 7, 100 + h), (x1 - 7, 100 + h)
    if roll_deg:
        a = np.radians(roll_deg)
        rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        pts = (pts - (100, 100)) @ rot.T + (100, 100)
    return pts


def test_frontal_values():
    s = L.signals_from_landmarks(synthetic_face())
    assert s.yaw == pytest.approx(0.0, abs=1e-9)
    assert s.pitch == pytest.approx(40 / 100)
    assert s.ear == pytest.approx(0.3)
    assert s.mouth == pytest.approx(1.0)


def test_yaw_sign_follows_nose():
    assert L.signals_from_landmarks(synthetic_face(nose_dx=30)).yaw == pytest.approx(0.5)
    assert L.signals_from_landmarks(synthetic_face(nose_dx=-30)).yaw == pytest.approx(-0.5)


def test_horizontal_flip_flips_yaw():
    pts = synthetic_face(nose_dx=20)
    flipped = pts.copy()
    flipped[:, 0] = 200 - flipped[:, 0]
    # swap the left/right index sets as a mirrored image would
    for a, b in ((L.CHEEK_IMG_LEFT, L.CHEEK_IMG_RIGHT), (L.EYE_OUTER_IMG_LEFT, L.EYE_OUTER_IMG_RIGHT),
                 (L.MOUTH_IMG_LEFT, L.MOUTH_IMG_RIGHT)):
        flipped[[a, b]] = flipped[[b, a]]
    assert L.signals_from_landmarks(flipped).yaw == pytest.approx(-L.signals_from_landmarks(pts).yaw)


def test_roll_invariance():
    a = L.signals_from_landmarks(synthetic_face(nose_dx=15, nose_dy=-10))
    b = L.signals_from_landmarks(synthetic_face(nose_dx=15, nose_dy=-10, roll_deg=25))
    assert b.yaw == pytest.approx(a.yaw, abs=1e-9) and b.pitch == pytest.approx(a.pitch, abs=1e-9)


def test_scale_invariance():
    pts = synthetic_face(nose_dx=10, mouth_w=72)
    a, b = L.signals_from_landmarks(pts), L.signals_from_landmarks(pts * 3.0)
    assert (a.yaw, a.pitch, a.ear, a.mouth) == pytest.approx((b.yaw, b.pitch, b.ear, b.mouth))


def test_planar_affine_tilt_keeps_ratios():
    """A flat photo tilted/rotated (affine approx.) keeps nose-ratio cues: why a photo cannot 'turn'."""
    pts = synthetic_face()
    shear = np.array([[0.7, 0.15], [0.05, 0.9]])  # foreshortening + skew of a tilted print
    moved = (pts - 100) @ shear.T + 100
    s = L.signals_from_landmarks(moved)
    assert abs(s.yaw) < 0.1  # far below the 0.35 needed for a turn challenge
    assert s.pitch == pytest.approx(0.4, abs=0.05)


def test_eyes_closed_and_smile():
    assert L.signals_from_landmarks(synthetic_face(eye_open=0.2)).ear == pytest.approx(0.06)
    assert L.signals_from_landmarks(synthetic_face(mouth_w=75)).mouth == pytest.approx(1.25)


def test_rejects_too_few_points():
    with pytest.raises(ValueError):
        L.signals_from_landmarks(np.zeros((10, 2)))
