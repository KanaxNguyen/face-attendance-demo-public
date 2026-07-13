# Face Attendance Demo

An educational, role-based localhost attendance system built with Flask, SQLite, MTCNN, FaceNet (`InceptionResnetV1(pretrained="vggface2")`), and cosine similarity. It demonstrates open-set facial recognition without storing camera frames or exposing biometric vectors.

> This is a classroom demonstration, not a production-ready identity or security system. It has no production-grade liveness detection. Use biometric data only with informed consent, appropriate access controls, and applicable privacy-law compliance. This public source repository deliberately excludes biometric embeddings, identity labels, camera images, attendance data, and secrets.

## Portals and permissions

- **Admin:** dashboard statistics; student and teacher account management; class/teacher assignment; FaceNet identity mapping; attendance audit, deletion, reset, and session export. Embeddings are never displayed.
- **Teacher:** assigned classes only; create/open/close sessions; live camera recognition; roster statistics; manual present/absent corrections; duplicate-safe attendance; previous sessions and CSV export.
- **Student:** own profile and history only; active sessions for their class; webcam check-in; similarity after a match; personal attendance statistics.

Authentication uses Flask sessions and Werkzeug password hashing. Inactive accounts cannot sign in. Page and API routes enforce role and record-level scope.

## Recognition pipeline

```text
Browser camera frame
  → MTCNN detection (exactly one face)
  → confidence, face-size, exposure, and blur checks
  → eye-landmark affine alignment to 160×160
  → FaceNet 512D embedding
  → L2 normalization
  → cosine similarity against the gallery
  → top-1 ≥ 0.64 and top-1 − top-2 ≥ 0.05
  → three consecutive matching frames
  → duplicate-safe SQLite attendance record
```

The models and artifacts are loaded once when `app.py` starts. CUDA is used when available; otherwise inference falls back to CPU. The loader validates the threshold, checks that every gallery vector is finite and 512-dimensional, safely converts identity keys to Python strings, and L2-normalizes all prototypes. Raw frames and enrollment images are not saved.

Recognition responses use these statuses:

| Status | Meaning |
|---|---|
| `RECOGNIZED` | Valid match; confirmation may still be in progress |
| `UNKNOWN` | Below threshold/margin, unmapped, or not the signed-in student |
| `NO_FACE` | No face detected |
| `MULTIPLE_FACES` | More than one face detected |
| `LOW_QUALITY` | Face too small, low confidence, poorly exposed, or blurred |
| `ALREADY_ATTENDED` | Unique session/student record already exists |
| `SESSION_CLOSED` | Check-in attempted outside an open session |
| `ERROR` | Invalid input or processing failure |

## Project structure

```text
face-attendance-demo/
├── app.py
├── face_recognition.py
├── database.py
├── templates/
│   ├── login.html
│   ├── admin.html
│   ├── teacher.html
│   └── student.html
├── static/
│   ├── app.js
│   └── style.css
├── models/
│   └── README.md
├── data/
│   └── .gitkeep
├── requirements.txt
└── README.md
```

`data/attendance.db` is generated automatically on first run and intentionally not committed so test or real attendance activity cannot be published accidentally. The two model artifact files are also ignored and must be supplied locally.

## Installation and run

Python 3.10–3.12 is recommended.

Before starting, place your own locally generated artifacts in `models/`:

```text
models/student_database.pkl
models/optimal_threshold.pkl
```

The gallery must be a dictionary of identity labels to finite 512-dimensional embeddings. The threshold must be a finite number between 0 and 1. Never commit artifacts created from real people to a public repository.

```powershell
cd face-attendance-demo
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
$env:FLASK_SECRET_KEY = "replace-with-a-long-random-local-secret"
python app.py
```

Open <http://127.0.0.1:5000>. The first startup may take longer while FaceNet initializes. If `FLASK_SECRET_KEY` is absent, the app creates a temporary key and logs a localhost-only warning; sessions then become invalid after restart.

### Local demonstration credentials

| Role | Username | Password |
|---|---|---|
| Admin | `admin` | `admin123` |
| Teacher | `teacher` | `teacher123` |
| Student | `student` | `student123` |

These credentials are deliberately easy for a localhost demonstration and **must be changed in any real deployment**. The other four seeded gallery students use `student2` through `student5` with the same demo-only password `student123`.

## Demonstration flow

1. Sign in as admin to inspect accounts, `CS101`, identity mappings, and privacy-safe gallery metadata.
2. Sign out and sign in as teacher; create a session for `CS101`, then open it.
3. Select **View live** to see the roster, camera, and present/absent statistics.
4. Sign in as the mapped student in another browser profile, select the open session, and enable the camera.
5. Hold one enrolled face steady for three accepted frames. The same student cannot be inserted twice.
6. The teacher can correct a roster row manually and export `/export/<session_id>` as CSV.
7. Close the session; the student history and percentage update from completed sessions.

Camera access requires browser permission. Localhost is treated as a secure context by current browsers. Webcam behavior still depends on camera hardware, drivers, lighting, and browser permission.

## Database schema

SQLite is initialized in `data/attendance.db` with:

- `users`: hashed credentials, role, active flag, creation time
- `students`: account, student code, name, primary class, mapped identity, active flag
- `teachers`: account, teacher code, name, active flag
- `classes`: code, name, assigned teacher
- `class_students`: many-to-many class enrollment
- `attendance_sessions`: class, teacher, subject, date/time, `DRAFT`/`OPEN`/`CLOSED`
- `attendance_records`: session, student, check-in, similarity, `FACE_RECOGNITION`/`MANUAL`, `PRESENT`/`ABSENT`

`UNIQUE(session_id, student_id)` prevents duplicate attendance at the database boundary.

## Resetting demo data

Use **Reset demo data** in the admin Overview and sign in again. For an offline hard reset, stop the app and delete `data/attendance.db`; the next run recreates the schema and seeds accounts, students, mappings, class, and memberships.

## Privacy, security, and limitations

- Keep real `models/student_database.pkl` artifacts private; they are ignored by this public repository.
- Use a strong environment-provided `FLASK_SECRET_KEY`; do not commit `.env` files or secrets.
- The demo does not store raw camera images and does not expose or log embedding vectors.
- It provides no liveness/anti-spoofing guarantee and may accept a photograph or screen replay.
- Accuracy varies by lighting, camera, pose, demographic coverage, gallery quality, and threshold calibration. No perfect accuracy is claimed.
- Flask’s development server and SQLite are intended for local demonstration, not internet exposure or concurrent production use.
- Account creation uses administrator-provided passwords; a real system needs password reset, rotation, CSRF defenses, rate limiting, audit trails, encryption at rest, consent/retention policy, and production session storage.
