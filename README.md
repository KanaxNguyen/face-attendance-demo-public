# Face Attendance Edge

A role-based classroom attendance system (Flask, SQLite, MTCNN, FaceNet `InceptionResnetV1(pretrained="vggface2")`, cosine matching) extended into an **anti-cheating, edge-deployable** check-in:

1. **Active liveness (challenge-response), verified on the server** — a random sequence of 2–3 actions (turn left/right, look up, smile, close-and-open eyes) with a one-time nonce and a 45 s expiry; the same identity must stay in front of the camera for the whole sequence.
2. **Location + network checks** — per-class campus geofence (browser GPS with an accuracy limit) and an allow-list of school network address ranges (CIDR), checked against the address the server sees.
3. **Edge inference** — detector and embedder exported to ONNX (FP32 and INT8), runnable without PyTorch, with a reproducible benchmark.

> This is an educational project, not a certified identity or anti-spoofing product. Use biometric data only with informed consent and applicable privacy-law compliance. The repository contains no biometric embeddings, camera images, attendance data or secrets; LFW (a public research face dataset) is used only for benchmarking and is never committed.

Measured numbers live in [`docs/benchmark/RESULTS.md`](docs/benchmark/RESULTS.md) (raw JSON alongside). A summary is at the end of this file.

## Portals and permissions

- **Admin:** dashboard; student/teacher accounts; class/teacher assignment; FaceNet identity mapping; attendance audit, deletion, reset, CSV export; can edit any class's check-in policy. Embeddings are never displayed.
- **Teacher:** assigned classes only; create/open/close sessions; **check-in policy per class** (geofence, network allow-list); live roster with **recent check-in attempts and failure reasons**; supervised camera kiosk on the teacher's own device; manual corrections; CSV export.
- **Student:** own profile and history; check-in to an open session of their class through location → network → liveness. Students can no longer use the plain recognition endpoint.

## Architecture

```text
 Student browser (phone / laptop)                 Edge server (e.g. Raspberry Pi 5 in the classroom)
 ───────────────────────────────                  ───────────────────────────────────────────────────
 navigator.geolocation (lat, lon, accuracy) ──►  POST /api/checkin/start
                                                   ├─ session OPEN? student enrolled? not already present?
                                                   ├─ network: client IP (request.remote_addr; X-Forwarded-For
                                                   │           only from TRUSTED_PROXIES) ∈ class CIDRs  → WRONG_NETWORK
                                                   ├─ geofence: accuracy ≤ limit → GPS_INACCURATE
                                                   │            haversine ≤ radius → OUT_OF_AREA / LOCATION_REQUIRED
                                                   └─ issue nonce + random 2–3 challenges (CSPRNG), TTL 45 s
 getUserMedia camera, JPEG every ~150 ms   ──►  POST /api/checkin/frame {nonce, image}
 (shows the current instruction)                   ├─ nonce bound to user+session, unexpired, single use
                                                   ├─ network re-checked on every frame
                                                   ├─ detector (MTCNN) → exactly one face → eye alignment → quality gate
                                                   ├─ FaceNet 512-D → gallery match (threshold + top-2 margin)
                                                   ├─ face mesh (MediaPipe Face Landmarker, 478 pts) → yaw, pitch,
                                                   │   eye-aspect ratio, mouth ratio
                                                   ├─ LivenessSession.update() — state machine, see below
                                                   └─ PASSED → attendance row (UNIQUE session+student) → CHECKED_IN
```

Frames are decoded into memory, processed and dropped; nothing visual is written to disk. A liveness session keeps only scalar baselines and one reference embedding in RAM and is discarded when it ends. The audit table `checkin_attempts` stores status codes only — no coordinates, IP addresses or images.

### Liveness state machine (`fa_edge/liveness.py`)

1. **Baseline** — 2 frames facing the camera (|yaw| ≤ 0.15), passing the quality gate, **recognised as the signed-in student** (threshold + margin). The first matched embedding becomes the session reference; the median of the baseline cues is the user's own neutral face.
2. **Challenges, in the issued order** — each is judged relative to the baseline:
   - `TURN_LEFT` / `TURN_RIGHT`: yaw changes by ≥ 0.35 in the right direction;
   - `LOOK_UP`: pitch ratio drops by ≥ 0.08;
   - `SMILE`: mouth width / inter-ocular distance ≥ 1.12 × baseline;
   - `BLINK`: eye-aspect ratio ≤ 0.60 × baseline, then back to ≥ 0.85 × baseline.
   A challenge must be seen *not* satisfied before it can count, so holding a smile (or a smiling photo) does not pass `SMILE`.
3. **Every frame** — exactly one face; cosine to the reference ≥ 0.40 (else `FACE_CHANGED`; on LFW the 5th percentile of same-person pair cosine is 0.55 and the 95th percentile of different-person pairs is 0.28, ONNX INT8); a confidently recognised *different* enrolled student fails immediately (`IDENTITY_MISMATCH`).
4. Limits — 45 s TTL (`CHALLENGE_EXPIRED`), 90 frames (`TOO_MANY_FRAMES`), 8 consecutive frames without a usable face (`FACE_LOST`).

Why landmark *ratios*: yaw is the nose-tip position between the two cheek contours, pitch the nose-tip position between the eye line and the chin, both after removing in-plane roll. For a real head the nose tip is out of the face plane, so turning or tilting moves it relative to those points. A flat print or screen keeps them (nearly) in the same proportion under tilt and rotation — the unit test `test_planar_affine_tilt_keeps_ratios` and attack A2 below check this.

Why on the server: the browser only supplies pixels. Thresholds, challenge order, nonce, identity and the final decision never leave the server, so a modified client cannot simply report "liveness passed".

### Statuses

| Status | Meaning |
|---|---|
| `CHALLENGE_ISSUED` | Location/network OK; nonce and challenges returned |
| `LIVENESS_IN_PROGRESS` | Frame accepted; `challenge`, `instruction`, `step` say what to do next |
| `CHECKED_IN` | Liveness passed and attendance recorded |
| `LIVENESS_FAILED` | `reason`: `FACE_CHANGED`, `IDENTITY_MISMATCH`, `MULTIPLE_FACES`, `FACE_LOST`, `TOO_MANY_FRAMES`, `EXPIRED` |
| `CHALLENGE_EXPIRED` / `INVALID_NONCE` | Nonce too old, unknown, already used, or belongs to someone else |
| `WRONG_NETWORK` | Server-observed client IP is outside the class's allowed CIDRs |
| `OUT_OF_AREA` | Reported position is farther than the radius from the campus centre |
| `GPS_INACCURATE` | Reported accuracy radius exceeds the class limit |
| `LOCATION_REQUIRED` | Location missing, denied or invalid while the class requires it |
| `ALREADY_ATTENDED` / `SESSION_CLOSED` / `UNKNOWN` | As before (duplicate, session not open, no mapped identity) |
| Teacher kiosk: `RECOGNIZED`, `NO_FACE`, `MULTIPLE_FACES`, `LOW_QUALITY`, `ERROR` | Supervised `/api/recognize` path |

### Location and network policy

Set per class on the teacher page (or by an admin): centre (*Use my current location* fills it from the teacher's device), radius 10–5000 m, maximum accepted GPS accuracy, and the allowed networks as CIDR blocks (IPv4/IPv6). The page shows the address the server currently sees for the teacher, which is the value to allow when the teacher is on the school Wi-Fi.

- **Wi-Fi name (SSID) cannot be checked.** Browsers expose no SSID/BSSID API. "On school Wi-Fi" is approximated by the *egress address range* the server observes. On an edge box inside the school LAN this is the private DHCP range of the Wi-Fi (e.g. `10.20.0.0/16`); for a server on the Internet it is the school's public NAT range.
- **Proxy headers.** The client address is `request.remote_addr`. `X-Forwarded-For` is honoured only when the TCP peer is listed in `TRUSTED_PROXIES` (e.g. `127.0.0.1/32` for nginx on the same box); the header is then read right-to-left, skipping trusted hops, so a value the client prepends is never chosen. Without the setting the header is ignored.
- **Geofence maths.** Great-circle (haversine) distance on a 6,371.0088 km sphere. Browsers report accuracy as a 95 % confidence radius; a fix is accepted only if accuracy ≤ the class limit **and** distance ≤ radius.

## Threat model and limits

| Attack | What stops it | Residual risk |
|---|---|---|
| Friend checks in remotely with the student's password | Liveness requires the enrolled face; geofence + network | — |
| Printed photo / photo on a screen held still or tilted | Challenges need 3D pose / expression change; measured (A1, A2) | — |
| Several photos of the victim swapped in order (turned, smiling…) | Random order, fresh-action rule, identity continuity, frame and time limits | **Partly effective only — measured (A3)**; a determined attacker with the right photos can pass pose/smile challenges |
| Replayed or deep-faked *video* that reacts to instructions, virtual camera | Random sequence and 45 s TTL raise effort | **Not prevented.** No texture/depth/screen-moiré PAD model, no device attestation |
| Fake GPS (developer tools, mock-location apps) | Accuracy limit; network check is server-side | **GPS alone is spoofable**; the combination raises the bar, it does not guarantee presence |
| Spoofed `X-Forwarded-For` | Ignored unless the peer is a trusted proxy | Misconfigured `TRUSTED_PROXIES` would reopen it |
| VPN/tunnel into the school network, or a student on campus Wi-Fi but outside the room | — | Not prevented; the radius should be the classroom building, not the whole city |
| Replaying a captured nonce | Nonce bound to user + session, single use, expiry | — |

Other limits: face-recognition accuracy varies with lighting, camera, pose and demographics; liveness thresholds were set from geometry and the LFW pose distribution, **not tuned on live users** (the genuine pass rate was not measured); Flask's development server and SQLite are for a classroom-scale demo; a real deployment also needs HTTPS, CSRF defences, rate limiting, password policies, encryption at rest and a consent/retention policy.

## Edge deployment

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt

# 1. models (downloads FaceNet vggface2 weights via facenet-pytorch on first use)
python -m fa_edge.export_onnx --out models/onnx            # MTCNN P/R/O-Net + FaceNet → ONNX, checked vs PyTorch
python -m fa_edge.quantize --calib 300                      # FaceNet static INT8 (QDQ), calibrated on LFW fold 0
mkdir -p .cache/models && curl -L -o .cache/models/face_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task

# 2. run (backend: torch | onnx | onnx-int8)
FA_BACKEND=onnx-int8 FLASK_SECRET_KEY=$(python -c 'import secrets;print(secrets.token_hex(32))') python app.py
```

On a Raspberry Pi 5 (64-bit OS) only the inference stack is needed: copy `models/onnx/`, `.cache/models/face_landmarker.task` and the code, then `pip install -r requirements-edge.txt` (no PyTorch) and run with `FA_BACKEND=onnx-int8`. Phones on the LAN need HTTPS for the camera and geolocation: set `FA_HOST=0.0.0.0 FA_TLS_CERT=… FA_TLS_KEY=…`, or terminate TLS in a reverse proxy listed in `TRUSTED_PROXIES`.

The ONNX detector is a numpy port of facenet-pytorch's MTCNN cascade (`fa_edge/mtcnn_onnx.py`) running the three exported networks on ONNX Runtime; resampling uses OpenCV `INTER_AREA` instead of torch's area interpolation, so boxes can differ slightly from the PyTorch path — the benchmark measures the resulting accuracy.

### Benchmark

```bash
pip install -r requirements-dev.txt                 # scikit-learn fetches LFW into .cache/ (not committed)
python -m bench.benchmark --device-name mac-m1pro   # all backends; each in its own process for peak RSS
python -m bench.benchmark --device-name rpi5 --backends onnx onnx-int8   # on the Pi
python -m bench.liveness_attacks --backend onnx-int8 --device-name mac-m1pro
python -m bench.report                              # → docs/benchmark/RESULTS.md
```

Reported per backend and device: per-stage latency p50/p95 (detect, face-mesh landmarks, embed, match against a 1,000-identity gallery), per-frame total and sequential FPS on 640×480 frames, server compute for a 10-frame check-in (JPEG decode + all stages + liveness update; excludes network, browser capture and the user's own movement time), peak RSS, model sizes, and LFW verification accuracy (9-fold CV on folds 1–9) with TAR@FAR = 1e-2 / 1e-3. LFW has no explicit licence and is distributed for research; it is used here for evaluation only. The FaceNet weights are facenet-pytorch's VGGFace2 model; check the VGGFace2 terms before any commercial use.

### Demo data

`models/student_database.pkl` and `models/optimal_threshold.pkl` are never committed. For a demo without anyone's real biometrics, build a gallery from public LFW identities:

```bash
python scripts/make_demo_gallery.py --backend onnx-int8 --people 5 --threshold <LFW threshold from docs/benchmark/*.json>
```

Demo accounts (localhost only — change them in any real deployment): `admin/admin123`, `teacher/teacher123`, `student/student123` (and `student2…` for further gallery identities).

## Tests

```bash
python -m pytest -q
```

Covers challenge generation and randomness, nonce expiry/ownership/single use, every challenge's pass condition, static-photo/face-swap/other-identity failures, landmark geometry (roll/scale invariance, flat-photo tilt), haversine and geofence boundaries, CIDR parsing (IPv4/IPv6/IPv4-mapped), proxy-header handling, and the HTTP status flow (`WRONG_NETWORK`, `OUT_OF_AREA`, `GPS_INACCURATE`, `LOCATION_REQUIRED`, `CHALLENGE_EXPIRED`, `INVALID_NONCE`, `LIVENESS_FAILED`, `CHECKED_IN`, `ALREADY_ATTENDED`) with the vision models replaced by scripted observations.

## Project structure

```text
app.py                 Flask routes (portals, policy API, check-in API, teacher kiosk)
database.py            SQLite schema + queries (class_policies, checkin_attempts added)
face_recognition.py    gallery loading, detection+alignment+quality, matching
fa_edge/
  liveness.py          challenges, nonce store, liveness state machine (pure Python)
  location.py          haversine geofence, CIDR check, proxy-safe client IP, policy evaluation
  landmarks.py         MediaPipe Face Landmarker wrapper + yaw/pitch/EAR/mouth cues
  observe.py           one frame → observation (the exact server path, shared with the benchmark)
  pipelines.py         torch / onnx / onnx-int8 backends
  mtcnn_onnx.py        MTCNN cascade in numpy on ONNX Runtime
  export_onnx.py       PyTorch → ONNX export with numerical check
  quantize.py          static INT8 quantisation of FaceNet
bench/                 LFW loader, benchmark, liveness attack test, report generator
docs/benchmark/        results (JSON + RESULTS.md)
scripts/               demo gallery builder
tests/                 pytest suite
```

## Measured results (summary)

Apple M1 Pro laptop (CPU only, 2 threads per backend, other apps running), 640×480 frames, from [`docs/benchmark/RESULTS.md`](docs/benchmark/RESULTS.md):

| Backend | Per-frame p50 / p95 (ms) | FPS | 10-frame check-in compute p50 (ms) | Peak RSS (MB) | Detector + embedder (MB) | LFW acc. (9-fold) | TAR@FAR=1e-3 |
|---|---|---|---|---|---|---|---|
| PyTorch FP32 | 295.2 / 313.9 | 3.9 | 2645 | 988 | 113.9 | 99.37% | 96.81% |
| ONNX FP32 | 110.8 / 164.4 | 8.8 | 1098 | 788 | 96.0 | 99.35% | 97.22% |
| ONNX INT8 (FaceNet) | 81.9 / 112.7 | 12.0 | 864 | 642 | 26.4 | 99.35% | 96.81% |

INT8 FaceNet embedding p50: 9.0 ms vs 31.3 ms (ONNX FP32) and 13.7 ms (PyTorch); LFW accuracy change vs PyTorch: −0.02 pp. Most of the PyTorch time is MTCNN (273.5 ms p50 vs 53.6 ms for the ONNX port). The face-mesh model (3.8 MB) runs in every backend.

Liveness presentation attacks (ONNX INT8, 158 LFW identities, real server path): static photo **0/158** passed, randomly tilted/hand-held print **0/60** passed, oracle attacker swapping between the victim's own photos **43/158 (27.2 %)** passed. Genuine (live student) pass rate: **not measured**. Raspberry Pi 5: **not measured** (no board available; commands above).
