"""SQLite persistence for the schedule-led face attendance demo."""

from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

from werkzeug.security import check_password_hash, generate_password_hash


BASE_DIR = Path(__file__).resolve().parent
DB_PATH = Path(os.getenv("ATTENDANCE_DB_PATH", BASE_DIR / "data" / "attendance.db"))
SCHEMA_VERSION = 6


def _connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys=ON")
    return connection


@contextmanager
def connection():
    db = _connect()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


SCHEMA = """
CREATE TABLE IF NOT EXISTS schema_meta (
    version INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    email TEXT NOT NULL UNIQUE COLLATE NOCASE,
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL CHECK(role IN ('STUDENT','TEACHER')),
    active INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS teachers (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL UNIQUE REFERENCES users(id) ON DELETE CASCADE,
    teacher_code TEXT NOT NULL UNIQUE,
    full_name TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS students (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL UNIQUE REFERENCES users(id) ON DELETE CASCADE,
    student_code TEXT NOT NULL UNIQUE,
    full_name TEXT NOT NULL,
    cohort TEXT NOT NULL,
    campus TEXT NOT NULL,
    face_identity TEXT UNIQUE,
    reference_image TEXT,
    active INTEGER NOT NULL DEFAULT 1
);
CREATE TABLE IF NOT EXISTS subjects (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    code TEXT NOT NULL UNIQUE,
    name TEXT NOT NULL,
    teacher_id INTEGER NOT NULL REFERENCES teachers(id)
);
CREATE TABLE IF NOT EXISTS enrollments (
    student_id INTEGER NOT NULL REFERENCES students(id) ON DELETE CASCADE,
    subject_id INTEGER NOT NULL REFERENCES subjects(id) ON DELETE CASCADE,
    PRIMARY KEY(student_id, subject_id)
);
CREATE TABLE IF NOT EXISTS schedule_entries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    subject_id INTEGER NOT NULL REFERENCES subjects(id),
    session_date TEXT NOT NULL,
    slot_number INTEGER NOT NULL,
    start_time TEXT NOT NULL,
    end_time TEXT NOT NULL,
    room TEXT NOT NULL,
    class_group TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT 'FAP_DEMO',
    status TEXT NOT NULL CHECK(status IN ('CLOSED','OPEN','UPCOMING')),
    UNIQUE(subject_id, session_date, slot_number)
);
CREATE TABLE IF NOT EXISTS attendance_records (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    schedule_entry_id INTEGER NOT NULL REFERENCES schedule_entries(id) ON DELETE CASCADE,
    student_id INTEGER NOT NULL REFERENCES students(id) ON DELETE CASCADE,
    checked_in_at TEXT NOT NULL,
    similarity REAL,
    method TEXT NOT NULL DEFAULT 'FACE_LIVENESS',
    status TEXT NOT NULL DEFAULT 'PRESENT',
    liveness_verified INTEGER NOT NULL DEFAULT 1,
    verification_summary TEXT NOT NULL,
    snapshot_filename TEXT,
    snapshot_front_filename TEXT,
    snapshot_left_filename TEXT,
    snapshot_right_filename TEXT,
    UNIQUE(schedule_entry_id, student_id)
);
CREATE TABLE IF NOT EXISTS manual_attendance_requests (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    schedule_entry_id INTEGER NOT NULL REFERENCES schedule_entries(id) ON DELETE CASCADE,
    student_id INTEGER NOT NULL REFERENCES students(id) ON DELETE CASCADE,
    snapshot_filename TEXT NOT NULL,
    requested_at TEXT NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('PENDING','APPROVED','REJECTED')),
    reviewed_at TEXT,
    reviewed_by_teacher_id INTEGER REFERENCES teachers(id),
    decision_note TEXT,
    UNIQUE(schedule_entry_id, student_id)
);
CREATE TABLE IF NOT EXISTS sync_state (
    provider TEXT PRIMARY KEY,
    last_synced_at TEXT NOT NULL,
    state TEXT NOT NULL,
    note TEXT NOT NULL
);
"""


def _schema_is_current(db: sqlite3.Connection) -> bool:
    table = db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='schema_meta'"
    ).fetchone()
    if not table:
        return False
    row = db.execute("SELECT version FROM schema_meta LIMIT 1").fetchone()
    return bool(row and int(row["version"]) == SCHEMA_VERSION)


def _migrate_supported_schema(db: sqlite3.Connection) -> bool:
    """Upgrade the current demo schema without deleting attendance history."""
    table = db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='schema_meta'"
    ).fetchone()
    if not table:
        return False
    row = db.execute("SELECT version FROM schema_meta LIMIT 1").fetchone()
    if not row or int(row["version"]) not in {4, 5}:
        return False
    columns = {item["name"] for item in db.execute("PRAGMA table_info(attendance_records)")}
    if "snapshot_filename" not in columns:
        db.execute("ALTER TABLE attendance_records ADD COLUMN snapshot_filename TEXT")
    for column in (
        "snapshot_front_filename", "snapshot_left_filename", "snapshot_right_filename"
    ):
        if column not in columns:
            db.execute(f"ALTER TABLE attendance_records ADD COLUMN {column} TEXT")
    db.execute("UPDATE schema_meta SET version=?", (SCHEMA_VERSION,))
    return True


def _drop_legacy_schema(db: sqlite3.Connection) -> None:
    db.execute("PRAGMA foreign_keys=OFF")
    for table in (
        "manual_attendance_requests", "attendance_records", "schedule_entries", "attendance_sessions",
        "enrollments", "class_students", "subjects", "classes", "students",
        "teachers", "users", "sync_state", "schema_meta",
    ):
        db.execute(f"DROP TABLE IF EXISTS {table}")
    db.execute("PRAGMA foreign_keys=ON")


def _seed(db: sqlite3.Connection, identities: Iterable[str]) -> None:
    names = [str(identity) for identity in identities]
    if not names:
        raise ValueError("The biometric gallery must contain at least one identity")

    def add_user(email: str, password: str, role: str) -> int:
        cursor = db.execute(
            "INSERT INTO users(email,password_hash,role) VALUES(?,?,?)",
            (email.lower(), generate_password_hash(password), role),
        )
        return int(cursor.lastrowid)

    teacher_user_id = add_user("lecturer@fpt.edu.vn", "Lecturer@2026", "TEACHER")
    teacher_id = int(db.execute(
        "INSERT INTO teachers(user_id,teacher_code,full_name) VALUES(?,?,?)",
        (teacher_user_id, "GV0001", "Giảng viên Demo"),
    ).lastrowid)

    subjects = {}
    for code, name in (
        ("DPL302m", "Deep Learning Project"),
        ("DSR301m", "Data Science Research"),
    ):
        subjects[code] = int(db.execute(
            "INSERT INTO subjects(code,name,teacher_id) VALUES(?,?,?)",
            (code, name, teacher_id),
        ).lastrowid)

    student_ids: list[int] = []
    for index, identity in enumerate(names, start=1):
        if index == 1:
            email = "student1@fpt.edu.vn"
            code = "HE204078"
        else:
            email = f"student{index}@fpt.edu.vn"
            code = f"HE2040{77 + index}"
        full_name = f"Sinh viên Demo {index:02d}"
        user_id = add_user(email, "FPTU@2026", "STUDENT")
        student_id = int(db.execute(
            """INSERT INTO students(
               user_id,student_code,full_name,cohort,campus,face_identity,reference_image
               ) VALUES(?,?,?,?,?,?,?)""",
            (user_id, code, full_name, "K20", "FPTU Hòa Lạc", identity,
             f"{identity.lower()}.png"),
        ).lastrowid)
        student_ids.append(student_id)
        for subject_id in subjects.values():
            db.execute(
                "INSERT INTO enrollments(student_id,subject_id) VALUES(?,?)",
                (student_id, subject_id),
            )

    timetable = (
        ("DPL302m", "2026-07-13", 1, "07:30", "09:50", "BE-311", "CLOSED"),
        ("DPL302m", "2026-07-15", 1, "07:30", "09:50", "BE-314", "CLOSED"),
        ("DSR301m", "2026-07-15", 2, "10:00", "12:20", "BE-314", "CLOSED"),
        ("DPL302m", "2026-07-16", 2, "10:00", "12:20", "BE-315", "OPEN"),
        ("DSR301m", "2026-07-17", 1, "07:30", "09:50", "BE-314", "UPCOMING"),
        ("DPL302m", "2026-07-17", 2, "10:00", "12:20", "BE-314", "UPCOMING"),
    )
    schedule_ids: list[int] = []
    for code, date, slot, start, end, room, status in timetable:
        schedule_ids.append(int(db.execute(
            """INSERT INTO schedule_entries(
               subject_id,session_date,slot_number,start_time,end_time,room,class_group,status
               ) VALUES(?,?,?,?,?,?,?,?)""",
            (subjects[code], date, slot, start, end, room, "SE1904", status),
        ).lastrowid))

    primary_student = student_ids[0]
    for schedule_id, checked_in_at, similarity in (
        (schedule_ids[0], "2026-07-13T07:24:18", 0.8912),
        (schedule_ids[1], "2026-07-15T07:27:43", 0.9038),
        (schedule_ids[2], "2026-07-15T09:56:09", 0.8826),
    ):
        db.execute(
            """INSERT INTO attendance_records(
               schedule_entry_id,student_id,checked_in_at,similarity,verification_summary
               ) VALUES(?,?,?,?,?)""",
            (schedule_id, primary_student, checked_in_at, similarity,
             "1 face · 5-second stable scan · blink + smile liveness passed"),
        )

    db.execute(
        "INSERT INTO sync_state(provider,last_synced_at,state,note) VALUES(?,?,?,?)",
        ("FAP", "2026-07-16T06:45:00+07:00", "SYNCED",
         "Demo schedule imported locally; no external FAP connection is used."),
    )


def initialize_database(identities: Iterable[str], seed_demo: bool = True) -> None:
    with connection() as db:
        if not _schema_is_current(db):
            if not _migrate_supported_schema(db):
                _drop_legacy_schema(db)
                db.executescript(SCHEMA)
                db.execute("DELETE FROM schema_meta")
                db.execute("INSERT INTO schema_meta(version) VALUES(?)", (SCHEMA_VERSION,))
        if seed_demo and db.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 0:
            _seed(db, identities)


def reset_demo_data(identities: Iterable[str]) -> None:
    with connection() as db:
        _drop_legacy_schema(db)
        db.executescript(SCHEMA)
        db.execute("INSERT INTO schema_meta(version) VALUES(?)", (SCHEMA_VERSION,))
        _seed(db, identities)


def healthcheck() -> bool:
    try:
        with connection() as db:
            return db.execute("SELECT 1").fetchone()[0] == 1
    except sqlite3.Error:
        return False


def _row(query: str, params: tuple[Any, ...] = ()) -> dict[str, Any] | None:
    with connection() as db:
        row = db.execute(query, params).fetchone()
        return dict(row) if row else None


def _rows(query: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
    with connection() as db:
        return [dict(row) for row in db.execute(query, params).fetchall()]


def authenticate_user(email: str, password: str) -> dict[str, Any] | None:
    user = _row("SELECT * FROM users WHERE email=? COLLATE NOCASE", (email.strip().lower(),))
    if not user or not user["active"] or not check_password_hash(user["password_hash"], password):
        return None
    user.pop("password_hash", None)
    return user


def get_user(user_id: int) -> dict[str, Any] | None:
    return _row("SELECT id,email,role,active FROM users WHERE id=?", (user_id,))


def get_student_by_user(user_id: int) -> dict[str, Any] | None:
    return _row(
        """SELECT s.*,u.email FROM students s
           JOIN users u ON u.id=s.user_id WHERE s.user_id=?""",
        (user_id,),
    )


def get_teacher_by_user(user_id: int) -> dict[str, Any] | None:
    return _row(
        """SELECT t.*,u.email FROM teachers t
           JOIN users u ON u.id=t.user_id WHERE t.user_id=?""",
        (user_id,),
    )


SCHEDULE_SELECT = """
SELECT se.*,sub.code AS subject_code,sub.name AS subject_name,
       t.full_name AS teacher_name,
       ar.id AS attendance_id,ar.checked_in_at,ar.similarity,
       CASE WHEN ar.id IS NOT NULL THEN ar.status
            WHEN se.status='CLOSED' THEN 'ABSENT'
            ELSE se.status END AS attendance_state
FROM schedule_entries se
JOIN subjects sub ON sub.id=se.subject_id
JOIN teachers t ON t.id=sub.teacher_id
JOIN enrollments e ON e.subject_id=sub.id AND e.student_id=?
LEFT JOIN attendance_records ar
  ON ar.schedule_entry_id=se.id AND ar.student_id=?
"""


def student_schedule(student_id: int) -> list[dict[str, Any]]:
    return _rows(
        SCHEDULE_SELECT + " ORDER BY se.session_date,se.start_time",
        (student_id, student_id),
    )


def student_dashboard(student_id: int) -> dict[str, Any]:
    schedule = student_schedule(student_id)
    completed = [item for item in schedule if item["status"] == "CLOSED"]
    present = sum(item["attendance_state"] == "PRESENT" for item in completed)
    current = next((item for item in schedule if item["status"] == "OPEN"), None)
    upcoming = [item for item in schedule if item["status"] == "UPCOMING"]
    return {
        "schedule": schedule,
        "current": current,
        "upcoming": upcoming,
        "stats": {
            "completed": len(completed),
            "present": present,
            "absent": len(completed) - present,
            "percentage": round(present * 100 / len(completed), 1) if completed else 0.0,
        },
        "sync": sync_status(),
    }


def get_schedule_entry(entry_id: int) -> dict[str, Any] | None:
    return _row(
        """SELECT se.*,sub.code AS subject_code,sub.name AS subject_name,
           t.full_name AS teacher_name
           FROM schedule_entries se JOIN subjects sub ON sub.id=se.subject_id
           JOIN teachers t ON t.id=sub.teacher_id WHERE se.id=?""",
        (entry_id,),
    )


def is_student_enrolled(entry_id: int, student_id: int) -> bool:
    return _row(
        """SELECT 1 AS allowed FROM schedule_entries se
           JOIN enrollments e ON e.subject_id=se.subject_id
           WHERE se.id=? AND e.student_id=?""",
        (entry_id, student_id),
    ) is not None


def student_for_identity(identity: str) -> dict[str, Any] | None:
    return _row(
        """SELECT s.*,u.email FROM students s JOIN users u ON u.id=s.user_id
           WHERE s.face_identity=? AND s.active=1 AND u.active=1""",
        (identity,),
    )


def get_attendance_record(entry_id: int, student_id: int) -> dict[str, Any] | None:
    return _row(
        "SELECT * FROM attendance_records WHERE schedule_entry_id=? AND student_id=?",
        (entry_id, student_id),
    )


def get_manual_request(request_id: int) -> dict[str, Any] | None:
    return _row(
        """SELECT mr.*,s.user_id,s.student_code,s.full_name,s.reference_image,
           se.status AS entry_status,se.subject_id,sub.code AS subject_code,
           sub.name AS subject_name,sub.teacher_id
           FROM manual_attendance_requests mr
           JOIN students s ON s.id=mr.student_id
           JOIN schedule_entries se ON se.id=mr.schedule_entry_id
           JOIN subjects sub ON sub.id=se.subject_id
           WHERE mr.id=?""",
        (request_id,),
    )


def manual_request_for_student(entry_id: int, student_id: int) -> dict[str, Any] | None:
    return _row(
        """SELECT * FROM manual_attendance_requests
           WHERE schedule_entry_id=? AND student_id=?""",
        (entry_id, student_id),
    )


def create_manual_request(entry_id: int, student_id: int, snapshot_filename: str) -> tuple[bool, dict[str, Any]]:
    now = datetime.now().isoformat(timespec="seconds")
    with connection() as db:
        entry = db.execute(
            "SELECT status,subject_id FROM schedule_entries WHERE id=?", (entry_id,)
        ).fetchone()
        if not entry or entry["status"] != "OPEN":
            raise RuntimeError("SESSION_CLOSED")
        if not db.execute(
            "SELECT 1 FROM enrollments WHERE subject_id=? AND student_id=?",
            (entry["subject_id"], student_id),
        ).fetchone():
            raise PermissionError("NOT_ENROLLED")
        if db.execute(
            "SELECT 1 FROM attendance_records WHERE schedule_entry_id=? AND student_id=?",
            (entry_id, student_id),
        ).fetchone():
            raise RuntimeError("ALREADY_ATTENDED")
        existing = db.execute(
            """SELECT * FROM manual_attendance_requests
               WHERE schedule_entry_id=? AND student_id=?""",
            (entry_id, student_id),
        ).fetchone()
        if existing and existing["status"] == "PENDING":
            return False, dict(existing)
        if existing:
            db.execute(
                """UPDATE manual_attendance_requests SET snapshot_filename=?,requested_at=?,
                   status='PENDING',reviewed_at=NULL,reviewed_by_teacher_id=NULL,decision_note=NULL
                   WHERE id=?""",
                (snapshot_filename, now, existing["id"]),
            )
            request_id = int(existing["id"])
        else:
            request_id = int(db.execute(
                """INSERT INTO manual_attendance_requests(
                   schedule_entry_id,student_id,snapshot_filename,requested_at,status
                   ) VALUES(?,?,?,?,'PENDING')""",
                (entry_id, student_id, snapshot_filename, now),
            ).lastrowid)
        return True, dict(db.execute(
            "SELECT * FROM manual_attendance_requests WHERE id=?", (request_id,)
        ).fetchone())


def manual_requests_for_teacher(teacher_id: int, pending_only: bool = False) -> list[dict[str, Any]]:
    status_filter = "AND mr.status='PENDING'" if pending_only else ""
    return _rows(
        f"""SELECT mr.*,s.student_code,s.full_name,se.session_date,se.slot_number,
            se.start_time,se.end_time,se.room,sub.code AS subject_code,
            sub.name AS subject_name
            FROM manual_attendance_requests mr
            JOIN students s ON s.id=mr.student_id
            JOIN schedule_entries se ON se.id=mr.schedule_entry_id
            JOIN subjects sub ON sub.id=se.subject_id
            WHERE sub.teacher_id=? {status_filter}
            ORDER BY CASE mr.status WHEN 'PENDING' THEN 0 ELSE 1 END,mr.requested_at DESC""",
        (teacher_id,),
    )


def review_manual_request(
    request_id: int, teacher_id: int, decision: str, note: str
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    decision = decision.upper()
    if decision not in {"APPROVED", "REJECTED"}:
        raise ValueError("Decision must be APPROVED or REJECTED")
    now = datetime.now().isoformat(timespec="seconds")
    with connection() as db:
        request_row = db.execute(
            """SELECT mr.*,se.status AS entry_status,sub.teacher_id
               FROM manual_attendance_requests mr
               JOIN schedule_entries se ON se.id=mr.schedule_entry_id
               JOIN subjects sub ON sub.id=se.subject_id WHERE mr.id=?""",
            (request_id,),
        ).fetchone()
        if not request_row:
            raise LookupError("Manual attendance request not found")
        if int(request_row["teacher_id"]) != int(teacher_id):
            raise PermissionError("This request is not assigned to you")
        if request_row["status"] != "PENDING":
            raise RuntimeError("REQUEST_ALREADY_REVIEWED")
        record = None
        if decision == "APPROVED":
            existing = db.execute(
                """SELECT * FROM attendance_records
                   WHERE schedule_entry_id=? AND student_id=?""",
                (request_row["schedule_entry_id"], request_row["student_id"]),
            ).fetchone()
            if existing:
                record = dict(existing)
            else:
                record_id = int(db.execute(
                    """INSERT INTO attendance_records(
                       schedule_entry_id,student_id,checked_in_at,similarity,method,status,
                       liveness_verified,verification_summary
                       ) VALUES(?,?,?,NULL,'MANUAL_REVIEW','PRESENT',0,?)""",
                    (request_row["schedule_entry_id"], request_row["student_id"], now,
                     "Teacher compared protected dataset portrait with current request photo"),
                ).lastrowid)
                record = dict(db.execute(
                    "SELECT * FROM attendance_records WHERE id=?", (record_id,)
                ).fetchone())
        db.execute(
            """UPDATE manual_attendance_requests SET status=?,reviewed_at=?,
               reviewed_by_teacher_id=?,decision_note=? WHERE id=?""",
            (decision, now, teacher_id, note.strip() or None, request_id),
        )
        updated = dict(db.execute(
            "SELECT * FROM manual_attendance_requests WHERE id=?", (request_id,)
        ).fetchone())
        return updated, record


def teacher_manual_attendance(
    entry_id: int, student_id: int, teacher_id: int, status: str, note: str = ""
) -> tuple[bool, dict[str, Any]]:
    """Let the assigned teacher set Present or Absent without face gates."""
    status = status.upper()
    if status not in {"PRESENT", "ABSENT"}:
        raise ValueError("Status must be PRESENT or ABSENT")
    now = datetime.now().isoformat(timespec="seconds")
    with connection() as db:
        scope = db.execute(
            """SELECT se.subject_id,sub.teacher_id
               FROM schedule_entries se JOIN subjects sub ON sub.id=se.subject_id
               WHERE se.id=?""",
            (entry_id,),
        ).fetchone()
        if not scope:
            raise LookupError("Schedule entry not found")
        if int(scope["teacher_id"]) != int(teacher_id):
            raise PermissionError("This class is not assigned to you")
        if not db.execute(
            "SELECT 1 FROM enrollments WHERE subject_id=? AND student_id=?",
            (scope["subject_id"], student_id),
        ).fetchone():
            raise LookupError("Student is not enrolled in this class")
        existing = db.execute(
            """SELECT * FROM attendance_records
               WHERE schedule_entry_id=? AND student_id=?""",
            (entry_id, student_id),
        ).fetchone()
        summary = f"Teacher marked {status.lower()} manually without automated face or liveness checks"
        if note.strip():
            summary += f" · {note.strip()}"
        if existing:
            record_id = int(existing["id"])
            db.execute(
                """UPDATE attendance_records SET checked_in_at=?,similarity=NULL,
                   method='TEACHER_MANUAL',status=?,liveness_verified=0,
                   verification_summary=? WHERE id=?""",
                (now, status, summary, record_id),
            )
            created = False
        else:
            record_id = int(db.execute(
                """INSERT INTO attendance_records(
                   schedule_entry_id,student_id,checked_in_at,similarity,method,status,
                   liveness_verified,verification_summary
                   ) VALUES(?,?,?,NULL,'TEACHER_MANUAL',?,0,?)""",
                (entry_id, student_id, now, status, summary),
            ).lastrowid)
            created = True
        return created, dict(db.execute(
            "SELECT * FROM attendance_records WHERE id=?", (record_id,)
        ).fetchone())


def student_portrait_for_teacher(student_id: int, teacher_id: int) -> dict[str, Any] | None:
    return _row(
        """SELECT DISTINCT s.id,s.student_code,s.full_name,s.reference_image
           FROM students s JOIN enrollments e ON e.student_id=s.id
           JOIN subjects sub ON sub.id=e.subject_id
           WHERE s.id=? AND sub.teacher_id=?""",
        (student_id, teacher_id),
    )


def attendance_snapshot_for_teacher(
    record_id: int, teacher_id: int, angle: str
) -> dict[str, Any] | None:
    columns = {
        "front": "COALESCE(ar.snapshot_front_filename,ar.snapshot_filename)",
        "left": "ar.snapshot_left_filename",
        "right": "ar.snapshot_right_filename",
    }
    expression = columns.get(angle.lower())
    if expression is None:
        raise ValueError("Unsupported snapshot angle")
    return _row(
        f"""SELECT ar.id,{expression} AS snapshot_filename,s.full_name,s.student_code
           FROM attendance_records ar
           JOIN students s ON s.id=ar.student_id
           JOIN schedule_entries se ON se.id=ar.schedule_entry_id
           JOIN subjects sub ON sub.id=se.subject_id
           WHERE ar.id=? AND sub.teacher_id=? AND {expression} IS NOT NULL""",
        (record_id, teacher_id),
    )


def record_face_attendance(
    entry_id: int, student_id: int, similarity: float, snapshot_filenames: dict[str, str],
    *, method: str = "FACE_LIVENESS", liveness_verified: bool = True,
    verification_summary: str = "1 face · 5-second scan · front/left/right captured · blink + smile passed",
) -> tuple[bool, dict[str, Any]]:
    with connection() as db:
        entry = db.execute(
            "SELECT status,subject_id FROM schedule_entries WHERE id=?", (entry_id,)
        ).fetchone()
        if not entry or entry["status"] != "OPEN":
            raise RuntimeError("SESSION_CLOSED")
        enrolled = db.execute(
            "SELECT 1 FROM enrollments WHERE subject_id=? AND student_id=?",
            (entry["subject_id"], student_id),
        ).fetchone()
        if not enrolled:
            raise PermissionError("NOT_ENROLLED")
        existing = db.execute(
            "SELECT * FROM attendance_records WHERE schedule_entry_id=? AND student_id=?",
            (entry_id, student_id),
        ).fetchone()
        if existing:
            return False, dict(existing)
        cursor = db.execute(
            """INSERT INTO attendance_records(
               schedule_entry_id,student_id,checked_in_at,similarity,method,liveness_verified,
               verification_summary,snapshot_front_filename,snapshot_left_filename,
               snapshot_right_filename
               ) VALUES(?,?,?,?,?,?,?,?,?,?)""",
            (entry_id, student_id, datetime.now().isoformat(timespec="seconds"),
             similarity, method, int(liveness_verified), verification_summary,
             Path(snapshot_filenames["FRONT"]).name,
             Path(snapshot_filenames["LEFT"]).name,
             Path(snapshot_filenames["RIGHT"]).name),
        )
        record = db.execute(
            "SELECT * FROM attendance_records WHERE id=?", (cursor.lastrowid,)
        ).fetchone()
        return True, dict(record)


def reset_all_demo_attendance() -> dict[str, Any]:
    """Clear attendance across every demo class while preserving accounts and schedules."""
    with connection() as db:
        records = db.execute(
            """SELECT snapshot_filename,snapshot_front_filename,snapshot_left_filename,
                      snapshot_right_filename FROM attendance_records"""
        ).fetchall()
        manual_requests = db.execute(
            "SELECT snapshot_filename FROM manual_attendance_requests"
        ).fetchall()
        deleted_records = db.execute("DELETE FROM attendance_records").rowcount
        deleted_requests = db.execute("DELETE FROM manual_attendance_requests").rowcount
        return {
            "record_files": [value for row in records for value in row if value],
            "manual_files": [row["snapshot_filename"] for row in manual_requests if row["snapshot_filename"]],
            "deleted_records": deleted_records,
            "deleted_requests": deleted_requests,
        }


def sync_status() -> dict[str, Any]:
    return _row("SELECT * FROM sync_state WHERE provider='FAP'") or {
        "provider": "FAP", "state": "DEMO", "last_synced_at": "—",
        "note": "Local demonstration data",
    }


def teacher_dashboard(teacher_id: int) -> dict[str, Any]:
    entries = _rows(
        """SELECT se.*,sub.code AS subject_code,sub.name AS subject_name,
           COUNT(e.student_id) AS roster_size,
           SUM(CASE WHEN ar.status='PRESENT' THEN 1 ELSE 0 END) AS present_count,
           SUM(CASE WHEN ar.status='ABSENT' THEN 1 ELSE 0 END) AS absent_count
           FROM schedule_entries se
           JOIN subjects sub ON sub.id=se.subject_id
           JOIN enrollments e ON e.subject_id=sub.id
           LEFT JOIN attendance_records ar
             ON ar.schedule_entry_id=se.id AND ar.student_id=e.student_id
           WHERE sub.teacher_id=?
           GROUP BY se.id ORDER BY se.session_date,se.start_time""",
        (teacher_id,),
    )
    return {
        "entries": entries, "sync": sync_status(),
        "manual_requests": manual_requests_for_teacher(teacher_id),
    }


def session_roster(entry_id: int, teacher_id: int | None = None) -> dict[str, Any]:
    entry = get_schedule_entry(entry_id)
    if not entry:
        raise LookupError("Schedule entry not found")
    if teacher_id is not None:
        subject = _row("SELECT teacher_id FROM subjects WHERE id=?", (entry["subject_id"],))
        if not subject or int(subject["teacher_id"]) != int(teacher_id):
            raise PermissionError("This class is not assigned to you")
    records = _rows(
        """SELECT s.id AS student_id,s.student_code,s.full_name,
           ar.id AS record_id,ar.checked_in_at,ar.similarity,ar.method,
           ar.liveness_verified,ar.verification_summary,
           CASE WHEN COALESCE(ar.snapshot_front_filename,ar.snapshot_filename) IS NULL THEN 0 ELSE 1 END AS has_front_snapshot,
           CASE WHEN ar.snapshot_left_filename IS NULL THEN 0 ELSE 1 END AS has_left_snapshot,
           CASE WHEN ar.snapshot_right_filename IS NULL THEN 0 ELSE 1 END AS has_right_snapshot,
           mr.id AS manual_request_id,mr.status AS manual_request_status,
           CASE WHEN ar.id IS NULL THEN 'UNMARKED' ELSE ar.status END AS status
           FROM enrollments e JOIN students s ON s.id=e.student_id
           LEFT JOIN attendance_records ar
             ON ar.student_id=s.id AND ar.schedule_entry_id=?
           LEFT JOIN manual_attendance_requests mr
             ON mr.student_id=s.id AND mr.schedule_entry_id=?
           WHERE e.subject_id=? ORDER BY s.student_code""",
        (entry_id, entry_id, entry["subject_id"]),
    )
    present = sum(row["status"] == "PRESENT" for row in records)
    absent = sum(row["status"] == "ABSENT" for row in records)
    return {
        "entry": entry,
        "records": records,
        "stats": {
            "total": len(records), "present": present, "absent": absent,
            "unmarked": len(records) - present - absent,
            "percentage": round(present * 100 / len(records), 1) if records else 0.0,
        },
    }
