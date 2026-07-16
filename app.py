"""Schedule-led student self-attendance demo using FaceNet and active liveness."""

from __future__ import annotations

import base64
import binascii
import io
import logging
import math
import os
import secrets
import threading
import time
from datetime import timedelta
from functools import wraps
from pathlib import Path
from typing import Any, Callable

from flask import Flask, Response, jsonify, redirect, render_template, request, send_file, session, url_for
from PIL import Image, UnidentifiedImageError
from werkzeug.exceptions import HTTPException

import database as db
from face_recognition import (
    SIMILARITY_MARGIN, check_face_quality, detect_and_align_face, load_face_models,
    load_gallery, load_threshold, recognize_face,
)
from liveness import analyze_liveness_cues, choose_challenges, evaluate_challenge, load_liveness_detectors, observe_frame


BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
REFERENCE_FACES_DIR = MODELS_DIR / "reference_faces"
MANUAL_REQUEST_DIR = BASE_DIR / "data" / "manual_requests"
ATTENDANCE_SNAPSHOT_DIR = BASE_DIR / "data" / "attendance_snapshots"
MAX_IMAGE_BYTES = 8 * 1024 * 1024
IDENTITY_SCAN_SECONDS = 5.0
LIVENESS_TIMEOUT_SECONDS = 45
POSE_LABELS = {"FRONT": "Chính diện", "LEFT": "Quay trái", "RIGHT": "Quay phải"}
POSE_INSTRUCTIONS = {
    "FRONT": "Nhìn thẳng vào camera để chụp góc chính diện.",
    "LEFT": "Quay nhẹ khuôn mặt sang trái và giữ ổn định.",
    "RIGHT": "Quay nhẹ khuôn mặt sang phải và giữ ổn định.",
}
APP_ENV = os.getenv("APP_ENV", "development").strip().lower()
IS_PRODUCTION = APP_ENV == "production"
DEMO_MODE = os.getenv("DEMO_MODE", "0" if IS_PRODUCTION else "1") == "1"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

secret = os.getenv("FLASK_SECRET_KEY")
if not secret:
    if IS_PRODUCTION:
        raise RuntimeError("FLASK_SECRET_KEY is required in production")
    secret = secrets.token_hex(32)
    logger.warning("FLASK_SECRET_KEY is not set; using a temporary local-demo key")

app = Flask(__name__)
app.config.update(
    SECRET_KEY=secret,
    MAX_CONTENT_LENGTH=12 * 1024 * 1024,
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=IS_PRODUCTION,
    SESSION_COOKIE_NAME="fptu_face_attendance",
    PERMANENT_SESSION_LIFETIME=timedelta(hours=8),
)

logger.info("Loading MTCNN, FaceNet, gallery, threshold, and liveness detectors...")
MTCNN_MODEL, FACENET_MODEL, DEVICE = load_face_models()
LIVENESS_DETECTORS = load_liveness_detectors()
GALLERY = load_gallery(MODELS_DIR / "student_database.pkl")
ARTIFACT_THRESHOLD = load_threshold(MODELS_DIR / "optimal_threshold.pkl")
configured_threshold = float(os.getenv("FACE_SIMILARITY_THRESHOLD", str(ARTIFACT_THRESHOLD)))
if not math.isfinite(configured_threshold) or not 0 <= configured_threshold <= 1:
    raise ValueError("FACE_SIMILARITY_THRESHOLD must be between 0 and 1")
THRESHOLD = configured_threshold
db.initialize_database(GALLERY.keys(), seed_demo=DEMO_MODE)
logger.info("Recognition ready on %s with %d gallery identities", DEVICE, len(GALLERY))

_model_lock = threading.Lock()
_state_lock = threading.RLock()
_recognition_states: dict[str, dict[str, Any]] = {}
_rate_limit_lock = threading.Lock()
_rate_limit_events: dict[tuple[str, str], list[float]] = {}


def csrf_token() -> str:
    token = session.get("_csrf_token")
    if not token:
        token = secrets.token_urlsafe(32)
        session["_csrf_token"] = token
    return str(token)


app.jinja_env.globals["csrf_token"] = csrf_token


@app.context_processor
def inject_demo_mode() -> dict[str, Any]:
    return {"demo_mode": DEMO_MODE}


def json_error(message: str, status_code: int = 400, code: str = "ERROR"):
    return jsonify(status=code, message=message), status_code


def _rate_limited(scope: str, maximum: int, window_seconds: int) -> bool:
    now = time.monotonic()
    key = (scope, request.remote_addr or "unknown")
    with _rate_limit_lock:
        recent = [stamp for stamp in _rate_limit_events.get(key, []) if now - stamp < window_seconds]
        limited = len(recent) >= maximum
        if not limited:
            recent.append(now)
        _rate_limit_events[key] = recent
    return limited


@app.before_request
def enforce_csrf():
    if request.method in {"GET", "HEAD", "OPTIONS"}:
        return None
    expected = session.get("_csrf_token")
    provided = request.headers.get("X-CSRF-Token") or request.form.get("csrf_token")
    if not expected or not provided or not secrets.compare_digest(str(expected), str(provided)):
        return json_error("Phiên làm việc đã hết hạn. Hãy tải lại trang.", 403, "CSRF_FAILED")
    return None


@app.after_request
def add_security_headers(response: Response):
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Permissions-Policy"] = "camera=(self), geolocation=(), microphone=()"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; img-src 'self' data:; media-src 'self' blob:; "
        "script-src 'self'; style-src 'self'; connect-src 'self'; "
        "frame-ancestors 'none'; base-uri 'self'; form-action 'self'"
    )
    if session.get("user_id") or request.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    if IS_PRODUCTION:
        response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
    return response


def login_required(view: Callable):
    @wraps(view)
    def wrapped(*args, **kwargs):
        user_id = session.get("user_id")
        user = db.get_user(int(user_id)) if user_id else None
        if not user or not user["active"]:
            session.clear()
            if request.path.startswith("/api/"):
                return json_error("Vui lòng đăng nhập lại.", 401, "UNAUTHORIZED")
            return redirect(url_for("login"))
        return view(*args, **kwargs)
    return wrapped


def role_required(role: str):
    def decorator(view: Callable):
        @wraps(view)
        @login_required
        def wrapped(*args, **kwargs):
            if session.get("role") != role:
                if request.path.startswith("/api/"):
                    return json_error("Bạn không có quyền thực hiện thao tác này.", 403, "FORBIDDEN")
                return redirect(url_for(str(session.get("role", "student")).lower()))
            return view(*args, **kwargs)
        return wrapped
    return decorator


def _student() -> dict[str, Any]:
    profile = db.get_student_by_user(int(session["user_id"]))
    if not profile or not profile["active"]:
        raise PermissionError("Tài khoản sinh viên không hoạt động")
    return profile


def _teacher() -> dict[str, Any]:
    profile = db.get_teacher_by_user(int(session["user_id"]))
    if not profile:
        raise PermissionError("Không tìm thấy hồ sơ giảng viên")
    return profile


def _body() -> dict[str, Any]:
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        raise ValueError("Dữ liệu gửi lên không hợp lệ")
    return data


def _decode_browser_image(payload: object) -> Image.Image:
    if not isinstance(payload, str) or "," not in payload:
        raise ValueError("Khung hình camera không hợp lệ")
    header, encoded = payload.split(",", 1)
    if header not in {"data:image/jpeg;base64", "data:image/png;base64", "data:image/webp;base64"}:
        raise ValueError("Chỉ chấp nhận khung hình JPEG, PNG hoặc WebP")
    try:
        image_bytes = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("Khung hình camera bị lỗi") from exc
    if not image_bytes or len(image_bytes) > MAX_IMAGE_BYTES:
        raise ValueError("Kích thước khung hình không hợp lệ")
    try:
        with Image.open(io.BytesIO(image_bytes)) as candidate:
            image = candidate.convert("RGB")
            if image.width < 80 or image.height < 80 or image.width * image.height > 16_000_000:
                raise ValueError("Kích thước ảnh không hợp lệ")
            return image.copy()
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("Không thể đọc khung hình camera") from exc


def _classify_face_pose(landmarks: Any) -> str | None:
    """Classify a gentle user-facing yaw from MTCNN eye/nose landmarks."""
    if landmarks is None or len(landmarks) < 3:
        return None
    left_eye_x = float(landmarks[0][0])
    right_eye_x = float(landmarks[1][0])
    nose_x = float(landmarks[2][0])
    eye_span = abs(right_eye_x - left_eye_x)
    if eye_span < 8.0:
        return None
    normalized_offset = (nose_x - (left_eye_x + right_eye_x) / 2.0) / eye_span
    if abs(normalized_offset) <= 0.10:
        return "FRONT"
    # Canvas frames are unmirrored: positive image offset corresponds to the
    # student's left turn as seen in the mirrored camera preview.
    if normalized_offset >= 0.14:
        return "LEFT"
    if normalized_offset <= -0.14:
        return "RIGHT"
    return None


def _remove_private_file(directory: Path, filename: object) -> None:
    safe_name = Path(str(filename or "")).name
    if safe_name:
        (directory / safe_name).unlink(missing_ok=True)


@app.route("/login", methods=["GET", "POST"])
def login():
    if session.get("user_id"):
        return redirect(url_for(str(session["role"]).lower()))
    error = None
    if request.method == "POST":
        if _rate_limited("password-login", 10, 300):
            error = "Bạn đã thử quá nhiều lần. Vui lòng chờ 5 phút."
        else:
            email = request.form.get("email", "").strip()
            password = request.form.get("password", "")
            user = db.authenticate_user(email, password)
            if user:
                session.clear()
                session.update(
                    user_id=user["id"], email=user["email"], role=user["role"], permanent=True
                )
                csrf_token()
                return redirect(url_for(str(user["role"]).lower()))
            error = "Email hoặc mật khẩu không đúng."
    return render_template("login.html", error=error)


@app.post("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


@app.get("/")
def root():
    return redirect(url_for("login"))


@app.get("/student")
@role_required("STUDENT")
def student():
    profile = _student()
    return render_template(
        "student.html", profile=profile, dashboard=db.student_dashboard(profile["id"])
    )


@app.get("/attendance/<int:entry_id>")
@role_required("STUDENT")
def attendance(entry_id: int):
    profile = _student()
    entry = db.get_schedule_entry(entry_id)
    if not entry or not db.is_student_enrolled(entry_id, profile["id"]):
        return redirect(url_for("student"))
    existing = db.get_attendance_record(entry_id, profile["id"])
    manual_request = db.manual_request_for_student(entry_id, profile["id"])
    return render_template(
        "attendance.html", profile=profile, entry=entry, existing=existing,
        manual_request=manual_request,
        threshold=THRESHOLD, identity_scan_seconds=IDENTITY_SCAN_SECONDS,
    )


@app.get("/teacher")
@role_required("TEACHER")
def teacher():
    profile = _teacher()
    return render_template(
        "teacher.html", profile=profile, dashboard=db.teacher_dashboard(profile["id"])
    )


@app.get("/api/schedule/sync")
@login_required
def api_schedule_sync():
    sync = db.sync_status()
    return jsonify(
        status="SYNCED", provider="FAP", demo=True,
        last_synced_at=sync["last_synced_at"],
        message="Lịch demo đã khớp với thời khóa biểu tuần 13–19/07/2026.",
    )


@app.post("/api/demo/reset")
@login_required
def api_demo_reset():
    if not DEMO_MODE:
        raise LookupError("Chức năng này chỉ có trong chế độ demo")
    if session.get("role") not in {"STUDENT", "TEACHER"}:
        raise PermissionError("Bạn không có quyền reset dữ liệu demo")
    reset = db.reset_all_demo_attendance()
    for filename in reset["record_files"]:
        _remove_private_file(ATTENDANCE_SNAPSHOT_DIR, filename)
    for filename in reset["manual_files"]:
        _remove_private_file(MANUAL_REQUEST_DIR, filename)
    with _state_lock:
        _recognition_states.clear()
    return jsonify(
        status="RESET", deleted_records=reset["deleted_records"],
        deleted_requests=reset["deleted_requests"],
        message="Đã reset toàn bộ kết quả điểm danh ở cả sinh viên và giảng viên.",
    )


@app.post("/api/demo/bypass")
@role_required("STUDENT")
def api_demo_bypass():
    if not DEMO_MODE:
        raise LookupError("Phím tắt Q chỉ có trong chế độ demo")
    data = _body()
    entry_id = int(data.get("entry_id", 0))
    profile = _student()
    entry = db.get_schedule_entry(entry_id)
    if not entry or entry["status"] != "OPEN" or not db.is_student_enrolled(entry_id, profile["id"]):
        return json_error("Phiên điểm danh demo không hợp lệ.", 403, "INVALID_DEMO_SESSION")
    if db.get_attendance_record(entry_id, profile["id"]):
        return json_error("Phiên này đã có kết quả. Hãy bấm Reset trước khi demo lại.", 409, "ALREADY_ATTENDED")

    reference_name = Path(str(profile.get("reference_image") or "")).name
    reference_path = REFERENCE_FACES_DIR / reference_name
    if not reference_name or not reference_path.is_file():
        raise LookupError("Không có ảnh dataset để tạo minh chứng demo")
    ATTENDANCE_SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    token = secrets.token_urlsafe(18)
    filenames = {code: f"demo-{token}-{code.lower()}.jpg" for code in POSE_LABELS}
    paths = {code: ATTENDANCE_SNAPSHOT_DIR / name for code, name in filenames.items()}
    with Image.open(reference_path) as source:
        reference = source.convert("RGB")
        for path in paths.values():
            reference.save(path, "JPEG", quality=90, optimize=True)
    try:
        created, record = db.record_face_attendance(
            entry_id, profile["id"], 1.0, filenames,
            method="DEMO_BYPASS", liveness_verified=False,
            verification_summary="DEMO shortcut Q · face recognition and liveness were not evaluated",
        )
        if not created:
            for path in paths.values():
                path.unlink(missing_ok=True)
    except Exception:
        for path in paths.values():
            path.unlink(missing_ok=True)
        raise
    with _state_lock:
        _recognition_states.pop(f"{session['user_id']}:{entry_id}", None)
    sequence = [{"code": code, "label": CHALLENGES_LABEL} for code, CHALLENGES_LABEL in (
        ("BLINK", "Chớp cả hai mắt"), ("SMILE", "Mỉm cười")
    )]
    return jsonify(
        status="RECOGNIZED", phase="COMPLETE", demo_bypass=True,
        identity_confirmed=True, enrollment_verified=True, liveness_passed=True,
        attendance_recorded=True, student_name=profile["full_name"],
        student_code=profile["student_code"], similarity=record["similarity"],
        checked_in_at=record["checked_in_at"], pose_captured=list(POSE_LABELS),
        pose_required=list(POSE_LABELS), pose_labels=POSE_LABELS,
        challenge_step=2, challenge_total=2, challenge_sequence=sequence,
        completed_challenge_codes=["BLINK", "SMILE"],
        message="Demo skip hoàn tất. Các bước được mô phỏng và không chạy nhận diện khuôn mặt.",
    )


@app.get("/api/attendance/<int:entry_id>")
@role_required("TEACHER")
def api_attendance(entry_id: int):
    return jsonify(db.session_roster(entry_id, teacher_id=_teacher()["id"]))


@app.post("/api/attendance/manual")
@role_required("TEACHER")
def api_teacher_manual_attendance():
    data = _body()
    entry_id = int(data.get("entry_id", 0))
    student_id = int(data.get("student_id", 0))
    status = str(data.get("status", "")).upper()
    note = str(data.get("note", "")).strip()
    if len(note) > 240:
        raise ValueError("Ghi chú không được quá 240 ký tự")
    created, record = db.teacher_manual_attendance(
        entry_id, student_id, _teacher()["id"], status, note
    )
    return jsonify(
        status=record["status"], created=created, record_id=record["id"],
        message=("Đã đánh dấu sinh viên có mặt."
                 if record["status"] == "PRESENT"
                 else "Đã đánh dấu sinh viên vắng mặt."),
    )


@app.get("/api/students/<int:student_id>/portrait")
@role_required("TEACHER")
def api_student_portrait(student_id: int):
    student = db.student_portrait_for_teacher(student_id, _teacher()["id"])
    if not student:
        raise LookupError("Không tìm thấy ảnh thẻ sinh viên trong lớp của bạn")
    filename = Path(str(student["reference_image"] or "")).name
    path = REFERENCE_FACES_DIR / filename
    if not filename or not path.is_file():
        raise LookupError("Sinh viên chưa có ảnh thẻ tham chiếu")
    return send_file(path, mimetype="image/png")


@app.get("/api/attendance-records/<int:record_id>/snapshot/<angle>")
@role_required("TEACHER")
def api_attendance_snapshot(record_id: int, angle: str):
    if angle.lower() not in {"front", "left", "right"}:
        raise LookupError("Góc ảnh không hợp lệ")
    item = db.attendance_snapshot_for_teacher(record_id, _teacher()["id"], angle)
    if not item:
        raise LookupError("Bản ghi này không có ảnh chụp lúc điểm danh")
    filename = Path(str(item["snapshot_filename"] or "")).name
    path = ATTENDANCE_SNAPSHOT_DIR / filename
    if not filename or not path.is_file():
        raise LookupError("Không tìm thấy ảnh chụp lúc điểm danh")
    return send_file(path, mimetype="image/jpeg")


@app.post("/api/manual-requests")
@role_required("STUDENT")
def api_create_manual_request():
    data = _body()
    entry_id = int(data.get("entry_id", 0))
    profile = _student()
    if db.get_attendance_record(entry_id, profile["id"]):
        return json_error("Bạn đã điểm danh buổi học này.", 409, "ALREADY_ATTENDED")
    current = db.manual_request_for_student(entry_id, profile["id"])
    if current and current["status"] == "PENDING":
        return jsonify(
            status="PENDING", request_id=current["id"], created=False,
            message="Yêu cầu của bạn đang chờ giảng viên duyệt.",
        )
    image = _decode_browser_image(data.get("image"))
    with _model_lock:
        detection = detect_and_align_face(image, MTCNN_MODEL)
        if detection["status"] != "OK":
            return jsonify(detection), 422
        quality = check_face_quality(
            detection["aligned_face"], detection["box"], detection["confidence"]
        )
    if not quality["ok"]:
        return jsonify(
            status="LOW_QUALITY", quality_reason=quality["reason"],
            message=quality["message"],
        ), 422

    MANUAL_REQUEST_DIR.mkdir(parents=True, exist_ok=True)
    filename = f"request-{secrets.token_urlsafe(18)}.jpg"
    destination = MANUAL_REQUEST_DIR / filename
    detection["aligned_face"].convert("RGB").save(destination, "JPEG", quality=90, optimize=True)
    try:
        created, request_row = db.create_manual_request(entry_id, profile["id"], filename)
    except Exception:
        destination.unlink(missing_ok=True)
        raise
    if current and current.get("snapshot_filename") != filename:
        (MANUAL_REQUEST_DIR / Path(str(current["snapshot_filename"])).name).unlink(missing_ok=True)
    return jsonify(
        status="PENDING", request_id=request_row["id"], created=created,
        message="Đã gửi ảnh hiện tại. Giảng viên sẽ so sánh với ảnh tham chiếu trong dataset.",
    ), 201 if created else 200


def _authorized_manual_request(request_id: int) -> dict[str, Any]:
    item = db.get_manual_request(request_id)
    if not item:
        raise LookupError("Không tìm thấy yêu cầu điểm danh bằng tay")
    if session["role"] == "STUDENT":
        if int(item["user_id"]) != int(session["user_id"]):
            raise PermissionError("Bạn không có quyền xem ảnh này")
    elif session["role"] == "TEACHER":
        if int(item["teacher_id"]) != int(_teacher()["id"]):
            raise PermissionError("Yêu cầu này không thuộc lớp của bạn")
    else:
        raise PermissionError("Bạn không có quyền xem ảnh này")
    return item


@app.get("/api/manual-requests/<int:request_id>/image/<kind>")
@login_required
def api_manual_request_image(request_id: int, kind: str):
    item = _authorized_manual_request(request_id)
    if item["status"] != "PENDING":
        raise LookupError("Ảnh yêu cầu đã được xóa sau khi duyệt")
    if kind == "reference":
        filename = Path(str(item["reference_image"] or "")).name
        path = REFERENCE_FACES_DIR / filename
    elif kind == "current":
        filename = Path(str(item["snapshot_filename"])).name
        path = MANUAL_REQUEST_DIR / filename
    else:
        raise LookupError("Loại ảnh không hợp lệ")
    if not filename or not path.is_file():
        raise LookupError("Không tìm thấy ảnh để đối chiếu")
    return send_file(path, mimetype="image/jpeg" if path.suffix.lower() == ".jpg" else "image/png")


@app.post("/api/manual-requests/<int:request_id>/review")
@role_required("TEACHER")
def api_review_manual_request(request_id: int):
    item = _authorized_manual_request(request_id)
    data = _body()
    decision = str(data.get("decision", "")).upper()
    note = str(data.get("note", "")).strip()
    if len(note) > 240:
        raise ValueError("Ghi chú không được quá 240 ký tự")
    reviewed, record = db.review_manual_request(
        request_id, _teacher()["id"], decision, note
    )
    snapshot = MANUAL_REQUEST_DIR / Path(str(item["snapshot_filename"])).name
    snapshot.unlink(missing_ok=True)
    return jsonify(
        status=reviewed["status"], attendance_recorded=record is not None,
        message=("Đã xác nhận sinh viên có mặt bằng duyệt thủ công."
                 if reviewed["status"] == "APPROVED"
                 else "Đã từ chối yêu cầu điểm danh bằng tay."),
    )


@app.post("/api/recognize")
@role_required("STUDENT")
def api_recognize():
    if _rate_limited("recognition-frame", 1200, 300):
        return json_error("Quá nhiều khung hình. Hãy thử lại sau.", 429, "RATE_LIMITED")
    data = _body()
    entry_id = int(data.get("entry_id", 0))
    image = _decode_browser_image(data.get("image"))
    entry = db.get_schedule_entry(entry_id)
    signed_in_student = _student()
    if not entry or not db.is_student_enrolled(entry_id, signed_in_student["id"]):
        return json_error("Bạn không thuộc lớp học này.", 403, "NOT_ENROLLED")
    if entry["status"] != "OPEN":
        return jsonify(status="SESSION_CLOSED", message="Phiên điểm danh hiện không mở.")

    existing = db.get_attendance_record(entry_id, signed_in_student["id"])
    if existing:
        return jsonify(
            status="ALREADY_ATTENDED", attendance_recorded=True,
            similarity=existing["similarity"], checked_in_at=existing["checked_in_at"],
            message="Bạn đã điểm danh buổi học này.",
        )

    with _model_lock:
        result = recognize_face(
            image, MTCNN_MODEL, FACENET_MODEL, DEVICE, GALLERY, THRESHOLD,
            SIMILARITY_MARGIN, return_aligned=True,
        )
        aligned_face = result.pop("_aligned_face", None)
        landmarks = result.pop("_landmarks", None)
        cues = analyze_liveness_cues(aligned_face, LIVENESS_DETECTORS) if aligned_face else None
        pose = _classify_face_pose(landmarks)

    state_key = f"{session['user_id']}:{entry_id}"
    if result["status"] != "RECOGNIZED":
        with _state_lock:
            _recognition_states.pop(state_key, None)
        return jsonify(result)

    matched = db.student_for_identity(result["student_name"])
    if not matched or matched["id"] != signed_in_student["id"]:
        with _state_lock:
            _recognition_states.pop(state_key, None)
        return jsonify(
            status="SELF_MISMATCH", identity_confirmed=False,
            message="Khuôn mặt không khớp với tài khoản đang đăng nhập.",
        )

    identity = result["student_name"]
    now = time.monotonic()
    with _state_lock:
        state = _recognition_states.get(state_key)
        if not state or state.get("identity") != identity:
            state = {
                "identity": identity, "count": 0, "phase": "IDENTITY",
                "identity_started_at": now, "pose_snapshots": {},
                "pose_similarities": {},
                "open_eye_frames": 0, "neutral_frames": 0, "motion_events": 0,
                "last_signature": None,
            }
            _recognition_states[state_key] = state

        if state["phase"] == "LIVENESS" and now > float(state["expires_at"]):
            _recognition_states.pop(state_key, None)
            return jsonify(
                status="LIVENESS_FAILED", enrollment_verified=True,
                message="Hai thử thách đã hết thời gian. Hãy bắt đầu lại.",
            )

        if state["phase"] == "IDENTITY":
            if cues:
                observe_frame(state, cues, baseline=True)
            state["count"] = int(state["count"]) + 1
            if pose and aligned_face is not None:
                previous_similarity = float(state["pose_similarities"].get(pose, -1.0))
                if float(result["similarity"]) > previous_similarity:
                    state["pose_similarities"][pose] = float(result["similarity"])
                    state["pose_snapshots"][pose] = aligned_face.copy()
            elapsed = min(IDENTITY_SCAN_SECONDS, now - float(state["identity_started_at"]))
            captured_poses = [code for code in POSE_LABELS if code in state["pose_snapshots"]]
            missing_pose = next((code for code in POSE_LABELS if code not in state["pose_snapshots"]), None)
            identity_confirmed = elapsed >= IDENTITY_SCAN_SECONDS and len(captured_poses) == len(POSE_LABELS)
            guidance = (
                "Đã đủ 3 góc. Giữ ổn định để hoàn tất mốc 5 giây."
                if missing_pose is None and elapsed < IDENTITY_SCAN_SECONDS
                else POSE_INSTRUCTIONS.get(missing_pose, "Giữ khuôn mặt trong khung camera.")
            )
            result.update(
                student_name=matched["full_name"], student_code=matched["student_code"],
                phase="IDENTITY", identity_confirmed=identity_confirmed,
                enrollment_verified=True, scan_elapsed_seconds=round(elapsed, 1),
                scan_required_seconds=IDENTITY_SCAN_SECONDS, attendance_recorded=False,
                pose_current=pose, pose_target=missing_pose, pose_captured=captured_poses,
                pose_required=list(POSE_LABELS), pose_labels=POSE_LABELS,
                message=guidance,
            )
            if not identity_confirmed:
                return jsonify(result)
            challenges = choose_challenges(state)
            challenge = challenges[0]
            state.update(
                phase="LIVENESS", challenges=challenges, challenge_index=0,
                challenge=challenge, completed_challenge_codes=[],
                expires_at=now + LIVENESS_TIMEOUT_SECONDS,
                challenge_confirm_started_at=None, challenge_evidence=False,
                motion_events=0,
            )
            result.update(
                status="LIVENESS_REQUIRED", phase="LIVENESS", liveness_passed=False,
                challenge_code=challenge["code"], challenge_label=challenge["label"],
                challenge_instruction=challenge["instruction"],
                challenge_expires_in=LIVENESS_TIMEOUT_SECONDS,
                challenge_seconds_remaining=challenge["required_seconds"],
                liveness_progress=0, liveness_required_seconds=challenge["required_seconds"],
                challenge_step=1, challenge_total=len(challenges),
                challenge_sequence=[{"code": item["code"], "label": item["label"]} for item in challenges],
                completed_challenge_codes=[],
                message="Danh tính đã khớp. Hãy hoàn thành đủ hai thử thách chống giả mạo.",
            )
            return jsonify(result)

        challenge = state["challenge"]
        evaluation = evaluate_challenge(state, cues, challenge, now) if cues else {
            "passed": False, "confirmation_elapsed": 0,
            "required_seconds": challenge["required_seconds"], "motion_observed": False,
            "gesture_detected": False,
        }
        challenges = state["challenges"]
        completed_codes = list(state["completed_challenge_codes"])
        result.update(
            status="LIVENESS_REQUIRED", student_name=matched["full_name"],
            student_code=matched["student_code"], phase="LIVENESS",
            identity_confirmed=True, enrollment_verified=True, liveness_passed=False,
            attendance_recorded=False, challenge_code=challenge["code"],
            challenge_label=challenge["label"],
            challenge_instruction=challenge["instruction"],
            challenge_expires_in=max(0, round(float(state["expires_at"]) - now)),
            challenge_seconds_remaining=round(max(
                0.0, float(evaluation["required_seconds"]) - float(evaluation["confirmation_elapsed"])
            ), 1),
            liveness_progress=evaluation["confirmation_elapsed"],
            liveness_required_seconds=evaluation["required_seconds"],
            gesture_detected=evaluation["gesture_detected"],
            motion_observed=evaluation["motion_observed"],
            challenge_step=int(state["challenge_index"]) + 1,
            challenge_total=len(challenges),
            challenge_sequence=[{"code": item["code"], "label": item["label"]} for item in challenges],
            completed_challenge_codes=completed_codes,
            pose_captured=list(POSE_LABELS), pose_required=list(POSE_LABELS), pose_labels=POSE_LABELS,
            message=challenge["instruction"],
        )
        if not evaluation["passed"]:
            return jsonify(result)

        completed_codes.append(challenge["code"])
        state["completed_challenge_codes"] = completed_codes
        next_index = int(state["challenge_index"]) + 1
        if next_index < len(challenges):
            next_challenge = challenges[next_index]
            state.update(
                challenge_index=next_index, challenge=next_challenge,
                challenge_confirm_started_at=None, challenge_evidence=False,
                motion_events=0,
            )
            result.update(
                challenge_code=next_challenge["code"],
                challenge_label=next_challenge["label"],
                challenge_instruction=next_challenge["instruction"],
                challenge_seconds_remaining=next_challenge["required_seconds"],
                liveness_progress=0,
                liveness_required_seconds=next_challenge["required_seconds"],
                challenge_step=next_index + 1,
                completed_challenge_codes=completed_codes,
                message=f"Đã hoàn thành bước {next_index}/2. Tiếp tục: {next_challenge['instruction']}",
            )
            return jsonify(result)

        snapshot_faces = dict(state.get("pose_snapshots", {}))
        sequence_payload = [{"code": item["code"], "label": item["label"]} for item in challenges]

    if any(code not in snapshot_faces for code in POSE_LABELS):
        with _state_lock:
            _recognition_states.pop(state_key, None)
        return json_error("Chưa thu đủ ba góc khuôn mặt. Hãy thử lại.", 422, "SNAPSHOT_FAILED")
    ATTENDANCE_SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    snapshot_token = secrets.token_urlsafe(18)
    snapshot_filenames = {
        code: f"attendance-{snapshot_token}-{code.lower()}.jpg" for code in POSE_LABELS
    }
    snapshot_paths = {
        code: ATTENDANCE_SNAPSHOT_DIR / filename for code, filename in snapshot_filenames.items()
    }
    for code, path in snapshot_paths.items():
        snapshot_faces[code].convert("RGB").save(path, "JPEG", quality=90, optimize=True)
    try:
        created, record = db.record_face_attendance(
            entry_id, matched["id"], float(result["similarity"]), snapshot_filenames
        )
        if not created:
            for path in snapshot_paths.values():
                path.unlink(missing_ok=True)
    except Exception:
        for path in snapshot_paths.values():
            path.unlink(missing_ok=True)
        raise
    finally:
        with _state_lock:
            _recognition_states.pop(state_key, None)
    return jsonify(
        status="RECOGNIZED" if created else "ALREADY_ATTENDED",
        phase="COMPLETE", identity_confirmed=True, enrollment_verified=True,
        liveness_passed=True, attendance_recorded=True,
        student_name=matched["full_name"], student_code=matched["student_code"],
        similarity=record["similarity"], checked_in_at=record["checked_in_at"],
        challenge_step=2, challenge_total=2, challenge_sequence=sequence_payload,
        completed_challenge_codes=[item["code"] for item in sequence_payload],
        pose_captured=list(POSE_LABELS), pose_required=list(POSE_LABELS), pose_labels=POSE_LABELS,
        message="Điểm danh thành công. Ba ảnh góc mặt đã được lưu để giảng viên đối chiếu.",
    )


@app.get("/health/live")
def health_live():
    return jsonify(status="OK")


@app.get("/health/ready")
def health_ready():
    if not GALLERY or not db.healthcheck():
        return jsonify(status="NOT_READY"), 503
    return jsonify(status="OK", device=str(DEVICE), gallery_size=len(GALLERY))


@app.errorhandler(413)
def too_large(_error):
    return json_error("Khung hình camera quá lớn.", 413, "IMAGE_TOO_LARGE")


@app.errorhandler(ValueError)
def invalid_request(error):
    return json_error(str(error), 400, "INVALID_REQUEST")


@app.errorhandler(PermissionError)
def forbidden(error):
    return json_error(str(error), 403, "FORBIDDEN")


@app.errorhandler(LookupError)
def not_found(error):
    return json_error(str(error), 404, "NOT_FOUND")


@app.errorhandler(RuntimeError)
def conflict(error):
    messages = {
        "SESSION_CLOSED": "Phiên điểm danh hiện không mở.",
        "ALREADY_ATTENDED": "Sinh viên đã điểm danh buổi học này.",
        "REQUEST_ALREADY_REVIEWED": "Yêu cầu này đã được xử lý.",
    }
    code = str(error)
    return json_error(messages.get(code, code), 409, code)


@app.errorhandler(Exception)
def unhandled(error):
    if isinstance(error, HTTPException):
        return error
    logger.exception("Unhandled request error")
    if request.path.startswith("/api/"):
        return json_error(str(error) if not IS_PRODUCTION else "Lỗi hệ thống.", 500)
    return render_template("error.html", message="Hệ thống gặp sự cố. Vui lòng thử lại."), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
