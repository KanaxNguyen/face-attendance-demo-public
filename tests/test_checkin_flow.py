"""HTTP-level status flow for student check-in, with the vision models replaced by fakes."""

import base64
import importlib
import io
import sys

import numpy as np
import pytest
from PIL import Image

from fa_edge.liveness import FaceSignals, FrameObservation, LivenessConfig, ChallengeStore

CAMPUS = (21.0130, 105.5270)


@pytest.fixture()
def app_module(tmp_path, monkeypatch):
    monkeypatch.setenv("FA_TESTING", "1")
    monkeypatch.setenv("FA_DB_PATH", str(tmp_path / "test.db"))
    monkeypatch.setenv("FLASK_SECRET_KEY", "test")
    for name in ("app", "database"):
        sys.modules.pop(name, None)
    module = importlib.import_module("app")
    module.app.config.update(TESTING=True)
    return module


def login(client, username, password):
    response = client.post("/login", data={"username": username, "password": password})
    assert response.status_code == 302


def jpeg():
    buf = io.BytesIO()
    Image.fromarray(np.full((120, 160, 3), 128, np.uint8)).save(buf, format="JPEG")
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


@pytest.fixture()
def opened(app_module):
    """Teacher creates and opens a session for CS101; returns (app_module, session_id, class_id)."""
    teacher = app_module.app.test_client()
    login(teacher, "teacher", "teacher123")
    class_id = app_module.db.list_classes()[0]["id"]
    sid = teacher.post("/api/sessions/create", json={"class_id": class_id, "subject_name": "CV", "start_time": "08:00"}).get_json()["session_id"]
    assert teacher.post(f"/api/sessions/{sid}/open").status_code == 200
    return app_module, sid, class_id, teacher


def set_policy(teacher, class_id, **policy):
    response = teacher.put(f"/api/classes/{class_id}/policy", json=policy)
    assert response.status_code == 200, response.get_json()


def student_client(app_module):
    client = app_module.app.test_client()
    login(client, "student", "student123")
    return client


def test_wrong_network(opened):
    app_module, sid, class_id, teacher = opened
    set_policy(teacher, class_id, require_network=True, allowed_cidrs="203.0.113.0/24")
    result = student_client(app_module).post("/api/checkin/start", json={"session_id": sid}).get_json()
    assert result["status"] == "WRONG_NETWORK"


def test_spoofed_forwarded_for_does_not_help(opened):
    app_module, sid, class_id, teacher = opened
    set_policy(teacher, class_id, require_network=True, allowed_cidrs="203.0.113.0/24")
    result = student_client(app_module).post("/api/checkin/start", json={"session_id": sid},
                                             headers={"X-Forwarded-For": "203.0.113.9"}).get_json()
    assert result["status"] == "WRONG_NETWORK"


def test_out_of_area_and_inaccurate_and_missing(opened):
    app_module, sid, class_id, teacher = opened
    set_policy(teacher, class_id, require_location=True, geo_lat=CAMPUS[0], geo_lon=CAMPUS[1],
               geo_radius_m=150, max_accuracy_m=50, require_network=True, allowed_cidrs="127.0.0.0/8")
    client = student_client(app_module)
    post = lambda **kw: client.post("/api/checkin/start", json={"session_id": sid, **kw}).get_json()["status"]
    assert post(lat=21.03, lon=105.53, accuracy=10) == "OUT_OF_AREA"
    assert post(lat=CAMPUS[0], lon=CAMPUS[1], accuracy=500) == "GPS_INACCURATE"
    assert post() == "LOCATION_REQUIRED"
    assert post(lat=CAMPUS[0], lon=CAMPUS[1], accuracy=10) == "CHALLENGE_ISSUED"
    attempts = teacher.get(f"/api/attendance/{sid}").get_json()["attempts"]
    assert [a["status"] for a in attempts][:3] == ["LOCATION_REQUIRED", "GPS_INACCURATE", "OUT_OF_AREA"]


def test_policy_validation(opened):
    _, _, class_id, teacher = opened
    bad = teacher.put(f"/api/classes/{class_id}/policy", json={"require_location": True, "geo_lat": 200, "geo_lon": 0, "geo_radius_m": 100})
    assert bad.status_code == 400
    bad = teacher.put(f"/api/classes/{class_id}/policy", json={"require_network": True, "allowed_cidrs": ""})
    assert bad.status_code == 400


def test_student_cannot_edit_policy_or_use_kiosk(opened):
    app_module, sid, class_id, _ = opened
    client = student_client(app_module)
    assert client.put(f"/api/classes/{class_id}/policy", json={}).status_code == 403
    assert client.post("/api/recognize", json={"session_id": sid, "image": jpeg()}).status_code == 403


class Script:
    """Replace observe_frame with a scripted sequence of observations."""

    def __init__(self, frames):
        self.frames = list(frames)

    def __call__(self, rgb, own_identity):
        assert isinstance(rgb, np.ndarray)
        return self.frames.pop(0)


def neutral(**kw):
    s = dict(yaw=0.0, pitch=0.45, ear=0.30, mouth=1.0)
    s.update(kw)
    return FrameObservation(face_count=1, signals=FaceSignals(**s), embedding=np.eye(512, dtype=np.float32)[0],
                            identity_match=True, similarity=0.83)


def test_full_liveness_flow_records_attendance(opened, monkeypatch):
    app_module, sid, class_id, teacher = opened
    monkeypatch.setattr(app_module, "LIVENESS", ChallengeStore(LivenessConfig()))
    monkeypatch.setattr(app_module.LIVENESS, "issue", lambda owner, challenges=None, _orig=app_module.LIVENESS.issue: _orig(owner, ["TURN_LEFT", "SMILE"]))
    monkeypatch.setattr(app_module, "observe_frame", Script([neutral(), neutral(), neutral(yaw=0.55), neutral(), neutral(mouth=1.3)]))
    client = student_client(app_module)
    start = client.post("/api/checkin/start", json={"session_id": sid}).get_json()
    assert start["status"] == "CHALLENGE_ISSUED" and [c["code"] for c in start["challenges"]] == ["TURN_LEFT", "SMILE"]
    statuses = [client.post("/api/checkin/frame", json={"session_id": sid, "nonce": start["nonce"], "image": jpeg()}).get_json()["status"]
                for _ in range(5)]
    assert statuses == ["LIVENESS_IN_PROGRESS"] * 4 + ["CHECKED_IN"]
    roster = teacher.get(f"/api/attendance/{sid}").get_json()
    me = [r for r in roster["records"] if r["student_code"] == "S001"][0]
    assert me["status"] == "PRESENT" and me["method"] == "FACE_RECOGNITION" and me["similarity"] == pytest.approx(0.83)
    # nonce is single use, and a second start is refused
    again = client.post("/api/checkin/frame", json={"session_id": sid, "nonce": start["nonce"], "image": jpeg()}).get_json()
    assert again["status"] == "INVALID_NONCE"
    assert client.post("/api/checkin/start", json={"session_id": sid}).get_json()["status"] == "ALREADY_ATTENDED"


def test_photo_attack_fails_liveness(opened, monkeypatch):
    app_module, sid, _, _ = opened
    monkeypatch.setattr(app_module, "LIVENESS", ChallengeStore(LivenessConfig(max_frames=6)))
    monkeypatch.setattr(app_module, "observe_frame", Script([neutral()] * 7))
    client = student_client(app_module)
    start = client.post("/api/checkin/start", json={"session_id": sid}).get_json()
    results = [client.post("/api/checkin/frame", json={"session_id": sid, "nonce": start["nonce"], "image": jpeg()}).get_json()
               for _ in range(7)]
    assert results[-1]["status"] == "LIVENESS_FAILED" and results[-1]["reason"] == "TOO_MANY_FRAMES"


def test_expired_challenge(opened, monkeypatch):
    app_module, sid, _, _ = opened
    clock = {"t": 1000.0}
    monkeypatch.setattr(app_module, "LIVENESS", ChallengeStore(LivenessConfig(ttl_seconds=5), clock=lambda: clock["t"]))
    client = student_client(app_module)
    start = client.post("/api/checkin/start", json={"session_id": sid}).get_json()
    clock["t"] = 1006.0
    result = client.post("/api/checkin/frame", json={"session_id": sid, "nonce": start["nonce"], "image": jpeg()}).get_json()
    assert result["status"] == "CHALLENGE_EXPIRED"


def test_nonce_bound_to_user(opened, monkeypatch):
    app_module, sid, _, _ = opened
    start = student_client(app_module).post("/api/checkin/start", json={"session_id": sid}).get_json()
    other = app_module.app.test_client()
    login(other, "student2", "student123")
    response = other.post("/api/checkin/frame", json={"session_id": sid, "nonce": start["nonce"], "image": jpeg()})
    assert response.get_json()["status"] == "INVALID_NONCE"


def test_closed_session(opened):
    app_module, sid, _, teacher = opened
    teacher.post(f"/api/sessions/{sid}/close")
    assert student_client(app_module).post("/api/checkin/start", json={"session_id": sid}).get_json()["status"] == "SESSION_CLOSED"


def test_pages_render(opened):
    app_module, _, _, teacher = opened
    assert teacher.get("/teacher").status_code == 200
    page = student_client(app_module).get("/student")
    assert page.status_code == 200 and b"checkin-button" in page.data
