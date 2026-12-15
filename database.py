"""SQLite persistence for the localhost attendance demonstration."""

from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterable

from werkzeug.security import check_password_hash, generate_password_hash


DB_PATH = Path(os.getenv("FA_DB_PATH") or Path(__file__).resolve().parent / "data" / "attendance.db")


def _connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH, timeout=10)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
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
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('ADMIN','TEACHER','STUDENT')),
    active INTEGER NOT NULL DEFAULT 1 CHECK (active IN (0,1)),
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS teachers (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL UNIQUE REFERENCES users(id) ON DELETE CASCADE,
    teacher_code TEXT NOT NULL UNIQUE,
    full_name TEXT NOT NULL,
    active INTEGER NOT NULL DEFAULT 1 CHECK (active IN (0,1))
);
CREATE TABLE IF NOT EXISTS classes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    class_code TEXT NOT NULL UNIQUE,
    class_name TEXT NOT NULL,
    teacher_id INTEGER REFERENCES teachers(id) ON DELETE SET NULL
);
CREATE TABLE IF NOT EXISTS students (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL UNIQUE REFERENCES users(id) ON DELETE CASCADE,
    student_code TEXT NOT NULL UNIQUE,
    full_name TEXT NOT NULL,
    class_id INTEGER REFERENCES classes(id) ON DELETE SET NULL,
    face_identity TEXT UNIQUE,
    active INTEGER NOT NULL DEFAULT 1 CHECK (active IN (0,1))
);
CREATE TABLE IF NOT EXISTS class_students (
    class_id INTEGER NOT NULL REFERENCES classes(id) ON DELETE CASCADE,
    student_id INTEGER NOT NULL REFERENCES students(id) ON DELETE CASCADE,
    PRIMARY KEY (class_id, student_id)
);
CREATE TABLE IF NOT EXISTS attendance_sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    class_id INTEGER NOT NULL REFERENCES classes(id) ON DELETE CASCADE,
    teacher_id INTEGER NOT NULL REFERENCES teachers(id) ON DELETE CASCADE,
    subject_name TEXT NOT NULL,
    session_date TEXT NOT NULL,
    start_time TEXT NOT NULL,
    end_time TEXT,
    status TEXT NOT NULL DEFAULT 'DRAFT' CHECK (status IN ('DRAFT','OPEN','CLOSED'))
);
CREATE TABLE IF NOT EXISTS attendance_records (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL REFERENCES attendance_sessions(id) ON DELETE CASCADE,
    student_id INTEGER NOT NULL REFERENCES students(id) ON DELETE CASCADE,
    check_in_time TEXT NOT NULL,
    similarity REAL,
    method TEXT NOT NULL CHECK (method IN ('FACE_RECOGNITION','MANUAL')),
    status TEXT NOT NULL CHECK (status IN ('PRESENT','ABSENT')),
    UNIQUE (session_id, student_id)
);
CREATE TABLE IF NOT EXISTS class_policies (
    class_id INTEGER PRIMARY KEY REFERENCES classes(id) ON DELETE CASCADE,
    require_location INTEGER NOT NULL DEFAULT 0 CHECK (require_location IN (0,1)),
    geo_lat REAL,
    geo_lon REAL,
    geo_radius_m REAL,
    max_accuracy_m REAL NOT NULL DEFAULT 100,
    require_network INTEGER NOT NULL DEFAULT 0 CHECK (require_network IN (0,1)),
    allowed_cidrs TEXT NOT NULL DEFAULT '',
    updated_at TEXT
);
CREATE TABLE IF NOT EXISTS checkin_attempts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL REFERENCES attendance_sessions(id) ON DELETE CASCADE,
    student_id INTEGER NOT NULL REFERENCES students(id) ON DELETE CASCADE,
    status TEXT NOT NULL,
    reason TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_sessions_class ON attendance_sessions(class_id);
CREATE INDEX IF NOT EXISTS idx_attempts_session ON checkin_attempts(session_id);
CREATE INDEX IF NOT EXISTS idx_records_session ON attendance_records(session_id);
"""


def _full_name(identity: str) -> str:
    return " ".join(part.capitalize() for part in identity.replace("-", "_").split("_") if part)


def _seed(db: sqlite3.Connection, identities: Iterable[str]) -> None:
    def user(username: str, password: str, role: str) -> int:
        cur = db.execute(
            "INSERT INTO users(username,password_hash,role) VALUES(?,?,?)",
            (username, generate_password_hash(password), role),
        )
        return int(cur.lastrowid)

    user("admin", "admin123", "ADMIN")
    teacher_user = user("teacher", "teacher123", "TEACHER")
    teacher_id = int(db.execute(
        "INSERT INTO teachers(user_id,teacher_code,full_name) VALUES(?,?,?)",
        (teacher_user, "T001", "Demo Teacher"),
    ).lastrowid)
    class_id = int(db.execute(
        "INSERT INTO classes(class_code,class_name,teacher_id) VALUES(?,?,?)",
        ("CS101", "Computer Vision 101", teacher_id),
    ).lastrowid)

    names = list(dict.fromkeys(str(item) for item in identities))
    if not names:
        names = ["Demo_Student"]
    for index, identity in enumerate(names, start=1):
        username = "student" if index == 1 else f"student{index}"
        student_user = user(username, "student123", "STUDENT")
        student_id = int(db.execute(
            """INSERT INTO students(user_id,student_code,full_name,class_id,face_identity)
               VALUES(?,?,?,?,?)""",
            (student_user, f"S{index:03d}", _full_name(identity), class_id, identity),
        ).lastrowid)
        db.execute("INSERT INTO class_students(class_id,student_id) VALUES(?,?)", (class_id, student_id))


def initialize_database(identities: Iterable[str]) -> None:
    with connection() as db:
        db.executescript(SCHEMA)
        if db.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 0:
            _seed(db, identities)


def reset_demo_data(identities: Iterable[str]) -> None:
    with connection() as db:
        db.executescript(
            """DELETE FROM checkin_attempts; DELETE FROM class_policies;
            DELETE FROM attendance_records; DELETE FROM attendance_sessions;
            DELETE FROM class_students; DELETE FROM students; DELETE FROM classes;
            DELETE FROM teachers; DELETE FROM users; DELETE FROM sqlite_sequence;"""
        )
        _seed(db, identities)


def _rows(query: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
    with connection() as db:
        return [dict(row) for row in db.execute(query, params).fetchall()]


def _row(query: str, params: tuple[Any, ...] = ()) -> dict[str, Any] | None:
    rows = _rows(query, params)
    return rows[0] if rows else None


def authenticate_user(username: str, password: str) -> dict[str, Any] | None:
    record = _row("SELECT * FROM users WHERE username=? AND active=1", (username,))
    if not record or not check_password_hash(record["password_hash"], password):
        return None
    record.pop("password_hash", None)
    return record


def get_user(user_id: int) -> dict[str, Any] | None:
    return _row("SELECT id,username,role,active,created_at FROM users WHERE id=?", (user_id,))


def get_teacher_by_user(user_id: int) -> dict[str, Any] | None:
    return _row("SELECT * FROM teachers WHERE user_id=? AND active=1", (user_id,))


def get_student_by_user(user_id: int) -> dict[str, Any] | None:
    return _row(
        """SELECT s.*, c.class_code, c.class_name FROM students s
           LEFT JOIN classes c ON c.id=s.class_id WHERE s.user_id=? AND s.active=1""",
        (user_id,),
    )


def dashboard_statistics() -> dict[str, Any]:
    with connection() as db:
        stats = {
            "students": db.execute("SELECT COUNT(*) FROM students WHERE active=1").fetchone()[0],
            "teachers": db.execute("SELECT COUNT(*) FROM teachers WHERE active=1").fetchone()[0],
            "classes": db.execute("SELECT COUNT(*) FROM classes").fetchone()[0],
            "sessions": db.execute("SELECT COUNT(*) FROM attendance_sessions").fetchone()[0],
        }
        total = db.execute(
            """SELECT COUNT(*) FROM attendance_sessions x
               JOIN class_students cs ON cs.class_id=x.class_id WHERE x.status='CLOSED'"""
        ).fetchone()[0]
        present = db.execute(
            """SELECT COUNT(*) FROM attendance_records r JOIN attendance_sessions x ON x.id=r.session_id
               WHERE x.status='CLOSED' AND r.status='PRESENT'"""
        ).fetchone()[0]
        stats["attendance_rate"] = round(present * 100 / total, 1) if total else 0.0
        return stats


def list_students() -> list[dict[str, Any]]:
    return _rows(
        """SELECT s.*,u.username,u.active AS user_active,c.class_code,c.class_name
           FROM students s JOIN users u ON u.id=s.user_id LEFT JOIN classes c ON c.id=s.class_id
           ORDER BY s.student_code"""
    )


def list_teachers() -> list[dict[str, Any]]:
    return _rows(
        """SELECT t.*,u.username,u.active AS user_active,
           (SELECT COUNT(*) FROM classes c WHERE c.teacher_id=t.id) AS class_count
           FROM teachers t JOIN users u ON u.id=t.user_id ORDER BY t.teacher_code"""
    )


def list_classes(teacher_id: int | None = None) -> list[dict[str, Any]]:
    query = """SELECT c.*,t.full_name AS teacher_name,
               (SELECT COUNT(*) FROM class_students cs WHERE cs.class_id=c.id) AS student_count
               FROM classes c LEFT JOIN teachers t ON t.id=c.teacher_id"""
    params: tuple[Any, ...] = ()
    if teacher_id is not None:
        query += " WHERE c.teacher_id=?"
        params = (teacher_id,)
    return _rows(query + " ORDER BY c.class_code", params)


def list_face_identities(gallery_names: Iterable[str]) -> list[dict[str, Any]]:
    mapped = {row["face_identity"]: row for row in list_students() if row["face_identity"]}
    return [
        {
            "identity": name,
            "dimensions": 512,
            "mapped": name in mapped,
            "student_id": mapped.get(name, {}).get("id"),
            "student_code": mapped.get(name, {}).get("student_code"),
            "student_name": mapped.get(name, {}).get("full_name"),
        }
        for name in gallery_names
    ]


def create_student(data: dict[str, Any]) -> int:
    with connection() as db:
        user_id = int(db.execute(
            "INSERT INTO users(username,password_hash,role,active) VALUES(?,?, 'STUDENT',1)",
            (data["username"].strip(), generate_password_hash(data["password"])),
        ).lastrowid)
        student_id = int(db.execute(
            """INSERT INTO students(user_id,student_code,full_name,class_id,face_identity,active)
               VALUES(?,?,?,?,?,1)""",
            (user_id, data["student_code"].strip(), data["full_name"].strip(), data.get("class_id") or None, data.get("face_identity") or None),
        ).lastrowid)
        if data.get("class_id"):
            db.execute("INSERT OR IGNORE INTO class_students VALUES(?,?)", (data["class_id"], student_id))
        return student_id


def update_student(student_id: int, data: dict[str, Any]) -> None:
    with connection() as db:
        current = db.execute("SELECT * FROM students WHERE id=?", (student_id,)).fetchone()
        if not current:
            raise LookupError("Student not found")
        class_id = data.get("class_id", current["class_id"]) or None
        active = int(bool(data.get("active", current["active"])))
        db.execute(
            """UPDATE students SET student_code=?,full_name=?,class_id=?,face_identity=?,active=? WHERE id=?""",
            (data.get("student_code", current["student_code"]), data.get("full_name", current["full_name"]), class_id,
             data.get("face_identity", current["face_identity"]) or None, active, student_id),
        )
        db.execute("UPDATE users SET active=? WHERE id=?", (active, current["user_id"]))
        db.execute("DELETE FROM class_students WHERE student_id=?", (student_id,))
        if class_id:
            db.execute("INSERT INTO class_students VALUES(?,?)", (class_id, student_id))


def create_teacher(data: dict[str, Any]) -> int:
    with connection() as db:
        user_id = int(db.execute(
            "INSERT INTO users(username,password_hash,role,active) VALUES(?,?, 'TEACHER',1)",
            (data["username"].strip(), generate_password_hash(data["password"])),
        ).lastrowid)
        return int(db.execute(
            "INSERT INTO teachers(user_id,teacher_code,full_name,active) VALUES(?,?,?,1)",
            (user_id, data["teacher_code"].strip(), data["full_name"].strip()),
        ).lastrowid)


def update_teacher(teacher_id: int, data: dict[str, Any]) -> None:
    with connection() as db:
        current = db.execute("SELECT * FROM teachers WHERE id=?", (teacher_id,)).fetchone()
        if not current:
            raise LookupError("Teacher not found")
        active = int(bool(data.get("active", current["active"])))
        db.execute("UPDATE teachers SET teacher_code=?,full_name=?,active=? WHERE id=?", (
            data.get("teacher_code", current["teacher_code"]), data.get("full_name", current["full_name"]), active, teacher_id))
        db.execute("UPDATE users SET active=? WHERE id=?", (active, current["user_id"]))


def create_class(data: dict[str, Any]) -> int:
    with connection() as db:
        return int(db.execute(
            "INSERT INTO classes(class_code,class_name,teacher_id) VALUES(?,?,?)",
            (data["class_code"].strip(), data["class_name"].strip(), data.get("teacher_id") or None),
        ).lastrowid)


def update_class(class_id: int, data: dict[str, Any]) -> None:
    with connection() as db:
        current = db.execute("SELECT * FROM classes WHERE id=?", (class_id,)).fetchone()
        if not current:
            raise LookupError("Class not found")
        db.execute("UPDATE classes SET class_code=?,class_name=?,teacher_id=? WHERE id=?", (
            data.get("class_code", current["class_code"]), data.get("class_name", current["class_name"]),
            data.get("teacher_id", current["teacher_id"]) or None, class_id))


def map_identity(student_id: int, identity: str | None) -> None:
    with connection() as db:
        if not db.execute("SELECT 1 FROM students WHERE id=?", (student_id,)).fetchone():
            raise LookupError("Student not found")
        db.execute("UPDATE students SET face_identity=? WHERE id=?", (identity or None, student_id))


def create_session(teacher_id: int, data: dict[str, Any]) -> int:
    with connection() as db:
        class_id = int(data["class_id"])
        if not db.execute("SELECT 1 FROM classes WHERE id=? AND teacher_id=?", (class_id, teacher_id)).fetchone():
            raise PermissionError("Teachers may only create sessions for assigned classes")
        return int(db.execute(
            """INSERT INTO attendance_sessions(class_id,teacher_id,subject_name,session_date,start_time,status)
               VALUES(?,?,?,?,?,'DRAFT')""",
            (class_id, teacher_id, data["subject_name"].strip(), data.get("session_date") or date.today().isoformat(), data["start_time"]),
        ).lastrowid)


def get_session(session_id: int) -> dict[str, Any] | None:
    return _row(
        """SELECT x.*,c.class_code,c.class_name,t.full_name AS teacher_name
           FROM attendance_sessions x JOIN classes c ON c.id=x.class_id JOIN teachers t ON t.id=x.teacher_id
           WHERE x.id=?""", (session_id,))


def set_session_status(session_id: int, teacher_id: int, status: str) -> None:
    with connection() as db:
        current = db.execute("SELECT * FROM attendance_sessions WHERE id=? AND teacher_id=?", (session_id, teacher_id)).fetchone()
        if not current:
            raise PermissionError("Session is not assigned to this teacher")
        if status == "OPEN":
            db.execute("UPDATE attendance_sessions SET status='CLOSED',end_time=? WHERE teacher_id=? AND status='OPEN'", (datetime.now().strftime("%H:%M:%S"), teacher_id))
            db.execute("UPDATE attendance_sessions SET status='OPEN',end_time=NULL WHERE id=?", (session_id,))
        elif status == "CLOSED":
            db.execute("UPDATE attendance_sessions SET status='CLOSED',end_time=? WHERE id=?", (datetime.now().strftime("%H:%M:%S"), session_id))
        else:
            raise ValueError("Invalid session status")


def list_sessions(teacher_id: int | None = None, student_id: int | None = None, open_only: bool = False) -> list[dict[str, Any]]:
    query = """SELECT x.*,c.class_code,c.class_name,t.full_name AS teacher_name,
        (SELECT COUNT(*) FROM class_students cs WHERE cs.class_id=x.class_id) AS total_students,
        (SELECT COUNT(*) FROM attendance_records r WHERE r.session_id=x.id AND r.status='PRESENT') AS present_students
        FROM attendance_sessions x JOIN classes c ON c.id=x.class_id JOIN teachers t ON t.id=x.teacher_id"""
    where, params = [], []
    if teacher_id is not None:
        where.append("x.teacher_id=?"); params.append(teacher_id)
    if student_id is not None:
        where.append("EXISTS(SELECT 1 FROM class_students cs WHERE cs.class_id=x.class_id AND cs.student_id=?)"); params.append(student_id)
    if open_only:
        where.append("x.status='OPEN'")
    if where:
        query += " WHERE " + " AND ".join(where)
    return _rows(query + " ORDER BY x.session_date DESC,x.start_time DESC,x.id DESC", tuple(params))


def session_roster(session_id: int) -> dict[str, Any]:
    session_data = get_session(session_id)
    if not session_data:
        raise LookupError("Session not found")
    records = _rows(
        """SELECT s.id AS student_id,s.student_code,s.full_name,r.id AS record_id,r.check_in_time,
        r.similarity,r.method,COALESCE(r.status,'ABSENT') AS status
        FROM class_students cs JOIN students s ON s.id=cs.student_id
        LEFT JOIN attendance_records r ON r.student_id=s.id AND r.session_id=?
        WHERE cs.class_id=? AND s.active=1 ORDER BY s.student_code""",
        (session_id, session_data["class_id"]),
    )
    present = sum(item["status"] == "PRESENT" for item in records)
    return {"session": session_data, "records": records, "stats": {
        "total": len(records), "present": present, "absent": len(records) - present,
        "percentage": round(present * 100 / len(records), 1) if records else 0.0}}


def record_face_attendance(session_id: int, student_id: int, similarity: float) -> tuple[bool, dict[str, Any]]:
    now = datetime.now().isoformat(timespec="seconds")
    with connection() as db:
        session_row = db.execute("SELECT * FROM attendance_sessions WHERE id=?", (session_id,)).fetchone()
        if not session_row or session_row["status"] != "OPEN":
            raise RuntimeError("SESSION_CLOSED")
        if not db.execute("SELECT 1 FROM class_students WHERE class_id=? AND student_id=?", (session_row["class_id"], student_id)).fetchone():
            raise PermissionError("Student is not enrolled in this class")
        try:
            record_id = int(db.execute(
                """INSERT INTO attendance_records(session_id,student_id,check_in_time,similarity,method,status)
                   VALUES(?,?,?,?,'FACE_RECOGNITION','PRESENT')""",
                (session_id, student_id, now, similarity),
            ).lastrowid)
            return True, {"id": record_id, "check_in_time": now}
        except sqlite3.IntegrityError:
            existing = dict(db.execute("SELECT * FROM attendance_records WHERE session_id=? AND student_id=?", (session_id, student_id)).fetchone())
            return False, existing


def manual_attendance(session_id: int, student_id: int, status: str) -> None:
    if status not in {"PRESENT", "ABSENT"}:
        raise ValueError("Status must be PRESENT or ABSENT")
    with connection() as db:
        session_row = db.execute("SELECT class_id FROM attendance_sessions WHERE id=?", (session_id,)).fetchone()
        if not session_row or not db.execute("SELECT 1 FROM class_students WHERE class_id=? AND student_id=?", (session_row["class_id"], student_id)).fetchone():
            raise LookupError("Student is not enrolled in this session")
        db.execute(
            """INSERT INTO attendance_records(session_id,student_id,check_in_time,similarity,method,status)
               VALUES(?,?,?,NULL,'MANUAL',?) ON CONFLICT(session_id,student_id) DO UPDATE SET
               check_in_time=excluded.check_in_time,similarity=NULL,method='MANUAL',status=excluded.status""",
            (session_id, student_id, datetime.now().isoformat(timespec="seconds"), status),
        )


def delete_attendance(record_id: int) -> None:
    with connection() as db:
        if db.execute("DELETE FROM attendance_records WHERE id=?", (record_id,)).rowcount == 0:
            raise LookupError("Attendance record not found")


def all_attendance() -> list[dict[str, Any]]:
    return _rows(
        """SELECT r.*,s.student_code,s.full_name,c.class_code,x.subject_name,x.session_date
           FROM attendance_records r JOIN students s ON s.id=r.student_id
           JOIN attendance_sessions x ON x.id=r.session_id JOIN classes c ON c.id=x.class_id
           ORDER BY x.session_date DESC,r.check_in_time DESC"""
    )


def student_history(student_id: int) -> dict[str, Any]:
    records = _rows(
        """SELECT x.id AS session_id,x.subject_name,x.session_date,x.start_time,x.status AS session_status,
        c.class_code,COALESCE(r.status,'ABSENT') AS status,r.check_in_time,r.similarity,r.method
        FROM attendance_sessions x JOIN classes c ON c.id=x.class_id
        JOIN class_students cs ON cs.class_id=x.class_id AND cs.student_id=?
        LEFT JOIN attendance_records r ON r.session_id=x.id AND r.student_id=?
        WHERE x.status='CLOSED' ORDER BY x.session_date DESC,x.start_time DESC""", (student_id, student_id))
    present = sum(r["status"] == "PRESENT" for r in records)
    return {"records": records, "stats": {"total": len(records), "present": present,
        "absent": len(records)-present, "percentage": round(present*100/len(records), 1) if records else 0.0}}


def student_for_identity(identity: str) -> dict[str, Any] | None:
    return _row("SELECT * FROM students WHERE face_identity=? AND active=1", (identity,))


POLICY_FIELDS = ("require_location", "geo_lat", "geo_lon", "geo_radius_m", "max_accuracy_m", "require_network", "allowed_cidrs")


def get_class_policy(class_id: int) -> dict[str, Any] | None:
    return _row("SELECT * FROM class_policies WHERE class_id=?", (class_id,))


def save_class_policy(class_id: int, policy: dict[str, Any]) -> None:
    """Store an already-validated policy (see app._validate_policy)."""
    values = tuple(policy.get(name) for name in POLICY_FIELDS)
    with connection() as db:
        if not db.execute("SELECT 1 FROM classes WHERE id=?", (class_id,)).fetchone():
            raise LookupError("Class not found")
        db.execute(
            f"""INSERT INTO class_policies(class_id,{",".join(POLICY_FIELDS)},updated_at) VALUES(?,?,?,?,?,?,?,?,?)
                ON CONFLICT(class_id) DO UPDATE SET {",".join(f"{n}=excluded.{n}" for n in POLICY_FIELDS)},
                updated_at=excluded.updated_at""",
            (class_id, *values, datetime.now().isoformat(timespec="seconds")),
        )


def has_attendance(session_id: int, student_id: int) -> bool:
    return _row("SELECT 1 AS x FROM attendance_records WHERE session_id=? AND student_id=? AND status='PRESENT'",
                (session_id, student_id)) is not None


def log_checkin_attempt(session_id: int, student_id: int, status: str, reason: str | None = None) -> None:
    """Audit trail of check-in outcomes: status codes only, never coordinates, IPs or images."""
    with connection() as db:
        db.execute("INSERT INTO checkin_attempts(session_id,student_id,status,reason,created_at) VALUES(?,?,?,?,?)",
                   (session_id, student_id, status, reason, datetime.now().isoformat(timespec="seconds")))


def recent_attempts(session_id: int, limit: int = 50) -> list[dict[str, Any]]:
    return _rows(
        """SELECT a.status,a.reason,a.created_at,s.student_code,s.full_name FROM checkin_attempts a
           JOIN students s ON s.id=a.student_id WHERE a.session_id=? ORDER BY a.id DESC LIMIT ?""",
        (session_id, limit))
