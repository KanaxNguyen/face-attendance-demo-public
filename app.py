"""Role-based localhost FaceNet attendance application."""

from __future__ import annotations

import base64
import binascii
import csv
import io
import logging
import os
import secrets
import sqlite3
import threading
from functools import wraps
from pathlib import Path
from typing import Any, Callable

import time

import numpy as np
from flask import Flask, Response, jsonify, redirect, render_template, request, session, url_for
from PIL import Image, UnidentifiedImageError

import database as db
from face_recognition import (SIMILARITY_MARGIN, analyze_face, find_top_matches, load_gallery, load_threshold,
                              match_embedding, recognize_face)
from fa_edge.liveness import INSTRUCTIONS, ChallengeStore, FrameObservation, LivenessConfig
from fa_edge.location import evaluate_access, parse_cidrs, resolve_client_ip


BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
MAX_IMAGE_BYTES = 8 * 1024 * 1024
REQUIRED_CONSECUTIVE_FRAMES = 3

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

secret = os.getenv("FLASK_SECRET_KEY")
if not secret:
    secret = secrets.token_hex(32)
    logger.warning("FLASK_SECRET_KEY is not set; using a temporary localhost-only key.")

app = Flask(__name__)
app.config.update(
    SECRET_KEY=secret,
    MAX_CONTENT_LENGTH=12 * 1024 * 1024,
    JSON_SORT_KEYS=False,
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
)

TESTING = os.getenv("FA_TESTING") == "1"  # unit tests inject fakes instead of loading models
TRUSTED_PROXIES = parse_cidrs(os.getenv("TRUSTED_PROXIES", ""))  # e.g. "127.0.0.1/32" behind nginx on the same box

if TESTING:
    PIPELINE = LANDMARKER = None
    GALLERY: dict[str, np.ndarray] = {name: np.eye(512, dtype=np.float32)[i] for i, name in enumerate(("Test_Alice", "Test_Bob"))}
    THRESHOLD = 0.6
else:
    from fa_edge.landmarks import FaceMeshLandmarker
    from fa_edge.pipelines import make_pipeline

    logger.info("Loading detector, FaceNet (%s backend), face-mesh, gallery, and threshold once at startup...",
                os.getenv("FA_BACKEND", "torch"))
    PIPELINE = make_pipeline()
    LANDMARKER = FaceMeshLandmarker()
    GALLERY = load_gallery(MODELS_DIR / "student_database.pkl")
    THRESHOLD = load_threshold(MODELS_DIR / "optimal_threshold.pkl")
db.initialize_database(GALLERY.keys())
logger.info("Recognition ready (%s) with %d identities (threshold %.2f).",
            getattr(PIPELINE, "name", "test"), len(GALLERY), THRESHOLD)

_model_lock = threading.Lock()
_state_lock = threading.RLock()
_recognition_states: dict[str, dict[str, Any]] = {}
LIVENESS = ChallengeStore(LivenessConfig())


def json_error(message: str, status_code: int = 400, code: str = "ERROR"):
    return jsonify(status=code, message=message), status_code


def _wants_json() -> bool:
    return request.path.startswith("/api/") or request.is_json


def login_required(view: Callable):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if not session.get("user_id"):
            if _wants_json():
                return json_error("Authentication required.", 401, "UNAUTHORIZED")
            return redirect(url_for("login", next=request.path))
        user = db.get_user(int(session["user_id"]))
        if not user or not user["active"]:
            session.clear()
            return json_error("Account is inactive.", 401, "UNAUTHORIZED") if _wants_json() else redirect(url_for("login"))
        return view(*args, **kwargs)
    return wrapped


def role_required(*roles: str):
    def decorator(view: Callable):
        @wraps(view)
        @login_required
        def wrapped(*args, **kwargs):
            if session.get("role") not in roles:
                if _wants_json():
                    return json_error("You do not have permission for this action.", 403, "FORBIDDEN")
                return redirect(url_for(str(session.get("role", "")).lower()))
            return view(*args, **kwargs)
        return wrapped
    return decorator


def _body() -> dict[str, Any]:
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        raise ValueError("A JSON object is required.")
    return data


def _required(data: dict[str, Any], *fields: str) -> None:
    missing = [field for field in fields if not str(data.get(field, "")).strip()]
    if missing:
        raise ValueError("Missing required fields: " + ", ".join(missing))


def _teacher() -> dict[str, Any]:
    record = db.get_teacher_by_user(int(session["user_id"]))
    if not record:
        raise PermissionError("Teacher profile is inactive or missing.")
    return record


def _student() -> dict[str, Any]:
    record = db.get_student_by_user(int(session["user_id"]))
    if not record:
        raise PermissionError("Student profile is inactive or missing.")
    return record


def _can_access_session(session_id: int) -> dict[str, Any]:
    attendance_session = db.get_session(session_id)
    if not attendance_session:
        raise LookupError("Session not found.")
    role = session["role"]
    if role == "ADMIN":
        return attendance_session
    if role == "TEACHER" and attendance_session["teacher_id"] == _teacher()["id"]:
        return attendance_session
    if role == "STUDENT":
        student = _student()
        if any(item["id"] == session_id for item in db.list_sessions(student_id=student["id"])):
            return attendance_session
    raise PermissionError("This attendance session is outside your assigned scope.")


def _decode_browser_image(payload: object) -> np.ndarray:
    if not isinstance(payload, str) or not payload.strip():
        raise ValueError("A non-empty base64 image is required.")
    encoded = payload.split(",", 1)[1] if payload.startswith("data:") and "," in payload else payload
    try:
        image_bytes = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("Image is not valid base64 data.") from exc
    if not image_bytes or len(image_bytes) > MAX_IMAGE_BYTES:
        raise ValueError("Image is empty or exceeds the 8 MB limit.")
    try:
        with Image.open(io.BytesIO(image_bytes)) as candidate:
            candidate.verify()
        with Image.open(io.BytesIO(image_bytes)) as candidate:
            image = candidate.convert("RGB")
            if image.width < 80 or image.height < 80:
                raise ValueError("Image dimensions are too small.")
            if image.width * image.height > 16_000_000:
                raise ValueError("Image dimensions are too large.")
            return np.asarray(image).copy()
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("Uploaded data is not a supported image.") from exc


@app.route("/login", methods=["GET", "POST"])
def login():
    if session.get("user_id"):
        return redirect(url_for(session["role"].lower()))
    error = None
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        user = db.authenticate_user(username, password)
        if user:
            session.clear()
            session.update(user_id=user["id"], username=user["username"], role=user["role"])
            return redirect(url_for(user["role"].lower()))
        error = "Invalid username, password, or inactive account."
    return render_template("login.html", error=error)


@app.get("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


@app.get("/")
def root():
    return redirect(url_for("login"))


@app.get("/admin")
@role_required("ADMIN")
def admin():
    return render_template(
        "admin.html", role="ADMIN", username=session["username"], stats=db.dashboard_statistics(),
        students=db.list_students(), teachers=db.list_teachers(), classes=db.list_classes(),
        identities=db.list_face_identities(GALLERY.keys()), attendance=db.all_attendance(),
    )


@app.get("/teacher")
@role_required("TEACHER")
def teacher():
    profile = _teacher()
    return render_template(
        "teacher.html", role="TEACHER", username=session["username"], profile=profile,
        classes=db.list_classes(profile["id"]), sessions=db.list_sessions(teacher_id=profile["id"]),
        required_frames=REQUIRED_CONSECUTIVE_FRAMES,
    )


@app.get("/student")
@role_required("STUDENT")
def student():
    profile = _student()
    return render_template(
        "student.html", role="STUDENT", username=session["username"], profile=profile,
        active_sessions=db.list_sessions(student_id=profile["id"], open_only=True),
        history=db.student_history(profile["id"]), required_frames=REQUIRED_CONSECUTIVE_FRAMES,
    )


@app.post("/api/admin/students")
@role_required("ADMIN")
def api_create_student():
    data = _body(); _required(data, "username", "password", "student_code", "full_name")
    return jsonify(status="OK", id=db.create_student(data)), 201


@app.put("/api/admin/students/<int:student_id>")
@role_required("ADMIN")
def api_update_student(student_id: int):
    db.update_student(student_id, _body())
    return jsonify(status="OK")


@app.post("/api/admin/teachers")
@role_required("ADMIN")
def api_create_teacher():
    data = _body(); _required(data, "username", "password", "teacher_code", "full_name")
    return jsonify(status="OK", id=db.create_teacher(data)), 201


@app.put("/api/admin/teachers/<int:teacher_id>")
@role_required("ADMIN")
def api_update_teacher(teacher_id: int):
    db.update_teacher(teacher_id, _body())
    return jsonify(status="OK")


@app.post("/api/admin/classes")
@role_required("ADMIN")
def api_create_class():
    data = _body(); _required(data, "class_code", "class_name")
    return jsonify(status="OK", id=db.create_class(data)), 201


@app.put("/api/admin/classes/<int:class_id>")
@role_required("ADMIN")
def api_update_class(class_id: int):
    db.update_class(class_id, _body())
    return jsonify(status="OK")


@app.post("/api/admin/identities/map")
@role_required("ADMIN")
def api_map_identity():
    data = _body(); _required(data, "student_id")
    identity = data.get("identity") or None
    if identity and identity not in GALLERY:
        raise ValueError("Identity is not present in the FaceNet gallery.")
    db.map_identity(int(data["student_id"]), identity)
    return jsonify(status="OK")


@app.post("/api/admin/reset")
@role_required("ADMIN")
def api_reset_demo():
    db.reset_demo_data(GALLERY.keys())
    with _state_lock:
        _recognition_states.clear()
    LIVENESS.clear()
    session.clear()
    return jsonify(status="OK", message="Demo data reset. Please sign in again.")


@app.get("/api/admin/attendance")
@role_required("ADMIN")
def api_all_attendance():
    return jsonify(records=db.all_attendance())


@app.get("/api/sessions")
@role_required("TEACHER", "STUDENT")
def api_sessions():
    if session["role"] == "TEACHER":
        items = db.list_sessions(teacher_id=_teacher()["id"])
    else:
        items = db.list_sessions(student_id=_student()["id"], open_only=request.args.get("open") == "1")
    return jsonify(sessions=items)


@app.post("/api/sessions/create")
@role_required("TEACHER")
def api_create_session():
    data = _body(); _required(data, "class_id", "subject_name", "start_time")
    session_id = db.create_session(_teacher()["id"], data)
    return jsonify(status="OK", session_id=session_id), 201


@app.post("/api/sessions/<int:session_id>/open")
@role_required("TEACHER")
def api_open_session(session_id: int):
    db.set_session_status(session_id, _teacher()["id"], "OPEN")
    return jsonify(status="OK", message="Attendance session opened.")


@app.post("/api/sessions/<int:session_id>/close")
@role_required("TEACHER")
def api_close_session(session_id: int):
    db.set_session_status(session_id, _teacher()["id"], "CLOSED")
    return jsonify(status="OK", message="Attendance session closed.")


@app.get("/api/attendance/<int:session_id>")
@role_required("ADMIN", "TEACHER", "STUDENT")
def api_attendance(session_id: int):
    _can_access_session(session_id)
    roster = db.session_roster(session_id)
    if session["role"] == "STUDENT":
        student_id = _student()["id"]
        roster["records"] = [item for item in roster["records"] if item["student_id"] == student_id]
    else:
        roster["attempts"] = db.recent_attempts(session_id)
    return jsonify(roster)


@app.post("/api/attendance/manual")
@role_required("ADMIN", "TEACHER")
def api_manual_attendance():
    data = _body(); _required(data, "session_id", "student_id", "status")
    attendance_session = _can_access_session(int(data["session_id"]))
    if session["role"] == "TEACHER" and attendance_session["teacher_id"] != _teacher()["id"]:
        raise PermissionError("This session is not assigned to you.")
    db.manual_attendance(int(data["session_id"]), int(data["student_id"]), str(data["status"]).upper())
    return jsonify(status="OK", message="Attendance corrected.")


@app.delete("/api/attendance/<int:record_id>")
@role_required("ADMIN", "TEACHER")
def api_delete_attendance(record_id: int):
    records = [item for item in db.all_attendance() if item["id"] == record_id]
    if not records:
        raise LookupError("Attendance record not found.")
    _can_access_session(int(records[0]["session_id"]))
    db.delete_attendance(record_id)
    return jsonify(status="OK", message="Attendance record deleted.")


@app.post("/api/recognize")
@role_required("TEACHER")
def api_recognize():
    """Supervised kiosk mode on the teacher's device. Students must use /api/checkin/* (liveness)."""
    data = _body(); _required(data, "session_id", "image")
    session_id = int(data["session_id"])
    attendance_session = _can_access_session(session_id)
    if attendance_session["status"] != "OPEN":
        return jsonify(status="SESSION_CLOSED", message="This attendance session is not open.")
    image = _decode_browser_image(data["image"])
    with _model_lock:
        result = recognize_face(image, PIPELINE, GALLERY, THRESHOLD, SIMILARITY_MARGIN)
    state_key = f"{session['user_id']}:{session_id}"
    if result["status"] != "RECOGNIZED":
        with _state_lock:
            _recognition_states.pop(state_key, None)
        return jsonify(result)

    matched = db.student_for_identity(result["student_name"])
    if not matched:
        return jsonify(status="UNKNOWN", message="Recognized identity is not mapped to an active student.")
    identity = result["student_name"]
    with _state_lock:
        state = _recognition_states.setdefault(state_key, {"identity": None, "count": 0})
        state["count"] = int(state["count"]) + 1 if state["identity"] == identity else 1
        state["identity"] = identity
        count = int(state["count"])
    result.update(student_name=matched["full_name"], student_code=matched["student_code"],
                  consecutive_count=count, required_count=REQUIRED_CONSECUTIVE_FRAMES, attendance_recorded=False)
    if count >= REQUIRED_CONSECUTIVE_FRAMES:
        try:
            created, record = db.record_face_attendance(session_id, matched["id"], float(result["similarity"]))
        except RuntimeError:
            return jsonify(status="SESSION_CLOSED", message="This attendance session is closed.")
        result.update(attendance_recorded=created, record=record)
        if not created:
            result.update(status="ALREADY_ATTENDED", message="Attendance was already recorded for this session.")
        else:
            result["message"] = "Attendance recorded successfully."
        with _state_lock:
            _recognition_states.pop(state_key, None)
    return jsonify(result)


# ---------------------------------------------------------------- location / network policy

def client_ip() -> str | None:
    """Server-observed client address. X-Forwarded-For is honoured only from TRUSTED_PROXIES."""
    return resolve_client_ip(request.remote_addr, request.headers.get("X-Forwarded-For"), TRUSTED_PROXIES)


def _can_manage_class(class_id: int) -> None:
    if session["role"] == "ADMIN":
        return
    if not any(item["id"] == class_id for item in db.list_classes(_teacher()["id"])):
        raise PermissionError("This class is not assigned to you.")


def _validate_policy(data: dict[str, Any]) -> dict[str, Any]:
    def number(name: str, low: float, high: float) -> float:
        try:
            value = float(data.get(name))
        except (TypeError, ValueError):
            raise ValueError(f"{name} must be a number") from None
        if not np.isfinite(value) or not low <= value <= high:
            raise ValueError(f"{name} must be between {low:g} and {high:g}")
        return value

    policy: dict[str, Any] = {
        "require_location": int(bool(data.get("require_location"))),
        "require_network": int(bool(data.get("require_network"))),
        "geo_lat": None, "geo_lon": None, "geo_radius_m": None,
        "max_accuracy_m": number("max_accuracy_m", 5, 1000) if data.get("max_accuracy_m") not in (None, "") else 100.0,
    }
    if policy["require_location"]:
        policy.update(geo_lat=number("geo_lat", -90, 90), geo_lon=number("geo_lon", -180, 180),
                      geo_radius_m=number("geo_radius_m", 10, 5000))
    cidrs = parse_cidrs(str(data.get("allowed_cidrs") or ""))
    if policy["require_network"] and not cidrs:
        raise ValueError("Add at least one allowed network (CIDR) or disable the network check.")
    policy["allowed_cidrs"] = ", ".join(str(net) for net in cidrs)
    return policy


@app.get("/api/classes/<int:class_id>/policy")
@role_required("ADMIN", "TEACHER")
def api_get_policy(class_id: int):
    _can_manage_class(class_id)
    return jsonify(status="OK", policy=db.get_class_policy(class_id), your_ip=client_ip())


@app.put("/api/classes/<int:class_id>/policy")
@role_required("ADMIN", "TEACHER")
def api_put_policy(class_id: int):
    _can_manage_class(class_id)
    db.save_class_policy(class_id, _validate_policy(_body()))
    return jsonify(status="OK", message="Check-in policy saved.", policy=db.get_class_policy(class_id))


# ---------------------------------------------------------------- student check-in with liveness

def observe_frame(rgb: np.ndarray, own_identity: str | None) -> FrameObservation:
    """Run detector, FaceNet and face-mesh on one in-memory frame. Nothing is stored."""
    from fa_edge.landmarks import signals_from_landmarks

    face = analyze_face(rgb, PIPELINE)
    if face["status"] != "OK":
        return FrameObservation(face_count=int(face["face_count"]))
    meshes = LANDMARKER.detect(rgb)
    if len(meshes) > 1:
        return FrameObservation(face_count=len(meshes))
    if not meshes:
        return FrameObservation(face_count=0)
    embedding = face["embedding"]
    match = match_embedding(embedding, GALLERY, THRESHOLD, SIMILARITY_MARGIN)
    own_similarity = float(GALLERY[own_identity] @ embedding) if own_identity in GALLERY else None
    recognized = match["status"] == "RECOGNIZED"
    return FrameObservation(
        face_count=1, signals=signals_from_landmarks(meshes[0]), embedding=embedding,
        identity_match=recognized and match["student_name"] == own_identity,
        other_identity=recognized and match["student_name"] != own_identity,
        similarity=own_similarity, quality_ok=bool(face["quality"]["ok"]),
    )


def _checkin_context(session_id: int) -> tuple[dict[str, Any], dict[str, Any]]:
    attendance_session = _can_access_session(session_id)
    return attendance_session, _student()


def _finish(session_id: int, student_id: int, payload: dict[str, Any], reason: str | None = None):
    db.log_checkin_attempt(session_id, student_id, payload["status"], reason or payload.get("reason"))
    return jsonify(payload)


@app.post("/api/checkin/start")
@role_required("STUDENT")
def api_checkin_start():
    data = _body(); _required(data, "session_id")
    session_id = int(data["session_id"])
    attendance_session, student = _checkin_context(session_id)
    if attendance_session["status"] != "OPEN":
        return jsonify(status="SESSION_CLOSED", message="This attendance session is not open.")
    if not student.get("face_identity"):
        return jsonify(status="UNKNOWN", message="Your account has no enrolled face identity. Contact the administrator.")
    if db.has_attendance(session_id, student["id"]):
        return jsonify(status="ALREADY_ATTENDED", message="Attendance was already recorded for this session.")
    access = evaluate_access(db.get_class_policy(attendance_session["class_id"]), client_ip(),
                             data.get("lat"), data.get("lon"), data.get("accuracy"))
    if access["status"] != "OK":
        return _finish(session_id, student["id"], {k: v for k, v in access.items()})
    item = LIVENESS.issue(f"{session['user_id']}:{session_id}")
    return jsonify(status="CHALLENGE_ISSUED", nonce=item.nonce, expires_in=int(item.config.ttl_seconds),
                   challenges=[{"code": c, "instruction": INSTRUCTIONS[c]} for c in item.challenges],
                   baseline_frames=item.config.baseline_frames, checks=access.get("checks", []),
                   message="Look straight at the camera, then follow the instructions.")


@app.post("/api/checkin/frame")
@role_required("STUDENT")
def api_checkin_frame():
    data = _body(); _required(data, "session_id", "nonce", "image")
    session_id = int(data["session_id"])
    attendance_session, student = _checkin_context(session_id)
    item, error = LIVENESS.get(str(data["nonce"]), f"{session['user_id']}:{session_id}")
    if error:
        messages = {"INVALID_NONCE": "Unknown or already used challenge. Start again.",
                    "CHALLENGE_EXPIRED": "The challenge expired. Start again."}
        if error == "CHALLENGE_EXPIRED":
            return _finish(session_id, student["id"], {"status": error, "message": messages[error]})
        return jsonify(status=error, message=messages[error])
    if attendance_session["status"] != "OPEN":
        LIVENESS.discard(item.nonce)
        return jsonify(status="SESSION_CLOSED", message="This attendance session is not open.")
    # The network check is repeated on every frame: it is server-observed and cheap.
    policy = db.get_class_policy(attendance_session["class_id"])
    if policy and policy.get("require_network"):
        network = evaluate_access({"require_network": 1, "allowed_cidrs": policy["allowed_cidrs"]}, client_ip(), None, None, None)
        if network["status"] != "OK":
            LIVENESS.discard(item.nonce)
            return _finish(session_id, student["id"], network)

    rgb = _decode_browser_image(data["image"])
    started = time.perf_counter()
    with _model_lock:
        observation = observe_frame(rgb, student.get("face_identity"))
    del rgb  # frames are never persisted
    result = item.update(observation)
    result["server_ms"] = round((time.perf_counter() - started) * 1000, 1)
    if result["status"] == "LIVENESS_FAILED":
        LIVENESS.discard(item.nonce)
        return _finish(session_id, student["id"], result)
    if result["status"] != "LIVENESS_PASSED":
        return jsonify(result)
    LIVENESS.discard(item.nonce)
    try:
        created, record = db.record_face_attendance(session_id, student["id"], float(result["similarity"]))
    except RuntimeError:
        return jsonify(status="SESSION_CLOSED", message="This attendance session is closed.")
    if not created:
        return jsonify(status="ALREADY_ATTENDED", message="Attendance was already recorded for this session.")
    payload = {"status": "CHECKED_IN", "message": "Liveness confirmed. Attendance recorded.",
               "similarity": result["similarity"], "record": record, "server_ms": result["server_ms"]}
    return _finish(session_id, student["id"], payload)


@app.get("/api/student/history")
@role_required("STUDENT")
def api_student_history():
    return jsonify(db.student_history(_student()["id"]))


@app.get("/export/<int:session_id>")
@role_required("ADMIN", "TEACHER")
def export_session(session_id: int):
    _can_access_session(session_id)
    roster = db.session_roster(session_id)
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(["Student code", "Full name", "Status", "Check-in time", "Similarity", "Method"])
    for item in roster["records"]:
        writer.writerow([item["student_code"], item["full_name"], item["status"], item["check_in_time"] or "",
                         "" if item["similarity"] is None else f"{item['similarity']:.4f}", item["method"] or ""])
    filename = f"attendance-session-{session_id}.csv"
    return Response("\ufeff" + stream.getvalue(), mimetype="text/csv; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="{filename}"'})


@app.errorhandler(413)
def too_large(_error):
    return json_error("Request is too large.", 413)


@app.errorhandler(Exception)
def unhandled(error):
    if isinstance(error, PermissionError):
        return json_error(str(error), 403, "FORBIDDEN")
    if isinstance(error, LookupError):
        return json_error(str(error), 404, "NOT_FOUND")
    if isinstance(error, (ValueError, KeyError, sqlite3.IntegrityError)):
        return json_error(str(error), 400)
    logger.exception("Unhandled request error")
    return json_error("An unexpected server error occurred.", 500)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
