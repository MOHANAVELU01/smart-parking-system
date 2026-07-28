# AI Smart Parking Management System

A multi-camera, AI-powered parking and gate-security system. It ingests RTSP
video from IP cameras or an NVR, detects and tracks every vehicle in view,
counts entries/exits across a user-drawn line, flags mis-parking, reads number
plates, and raises real-time alerts (including a full-screen warning when a
**blacklisted** vehicle appears). It ships as a Flask web app with a role-based
dashboard for a User and an Admin, backed by MongoDB.

Everything below is written so the project can be **rebuilt from scratch** — the
exact stack, versions, install order, configuration, data model, routes, and
build steps.

---

## Table of contents

1. [What it does](#what-it-does)
2. [Architecture](#architecture)
3. [Technology stack](#technology-stack)
4. [Prerequisites](#prerequisites)
5. [Installation (from source)](#installation-from-source)
6. [Configuration (`.env`)](#configuration-env)
7. [Running](#running)
8. [Accounts & login](#accounts--login)
9. [Feature guide](#feature-guide)
10. [Configuration files](#configuration-files)
11. [Settings reference (`app/config/settings.py`)](#settings-reference)
12. [Hardware auto-tiering](#hardware-auto-tiering)
13. [Database (MongoDB) data model](#database-mongodb-data-model)
14. [HTTP & WebSocket API reference](#http--websocket-api-reference)
15. [Streaming modes](#streaming-modes)
16. [Building the Windows `.exe`](#building-the-windows-exe)
17. [Project structure](#project-structure)
18. [Troubleshooting](#troubleshooting)

---

## What it does

- **Multi-camera live view** — a dashboard grid plus a dedicated page per camera,
  each with a live stream and bounding-box overlays.
- **Vehicle detection & classification** — YOLOv8 detects vehicles and a
  secondary classifier maps them to project categories: Car, Bike, Auto
  Rickshaw, Van, Bus, Truck, Heavy Vehicle.
- **Persistent tracking** — Ultralytics ByteTrack/BoT-SORT keeps a stable track
  ID per vehicle across frames and brief occlusion; **each camera owns its own
  model instance** so per-camera track state never corrupts.
- **Entry / exit counting** — a per-camera counting line (drawn in the UI);
  a vehicle crossing it is counted In or Out and stored.
- **Parking-slot occupancy** — draw polygon slots; the system reports each as
  OCCUPIED/FREE and flags mis-parking.
- **Mis-parking alerts** — two modes: (a) a vehicle straddling / outside drawn
  **slots**, and (b) on cameras with no slots, a vehicle outside the drawn
  **focus zone** (the permitted parking area).
- **Focus / exclusion zones** — draw an "only look here" focus polygon (the
  frame is cropped to it before inference, which also speeds detection) or an
  "ignore here" exclusion polygon (roads, trees).
- **Number-plate OCR** — EasyOCR reads Indian-format plates on stationary *and*
  slow-moving vehicles, with colour-based plate localisation, strict format
  validation, and cross-frame voting.
- **Blacklist** — Admin adds vehicles directly; Users submit requests the Admin
  accepts/rejects; a blacklisted plate seen on camera raises a **critical alert
  and a centre-screen popup on every dashboard**.
- **User ↔ Admin messages** — a message box in the blacklist-request area lets a
  User ask the Admin something; the Admin sees and replies.
- **Alerts & notifications** — bell dropdown, top-right toasts, and centre-screen
  security alerts, delivered live over a WebSocket.
- **Authentication & RBAC** — session login, separate User and Admin logins,
  role-aware sidebar.
- **Self-service password reset** — "Forgot password?" sends a one-time code by
  email (SMTP); the recovery address per account is fixed by the Admin on a
  **Privacy** page, so a code can only ever go to the registered inbox.

---

## Architecture

```
                 ┌──────────────────────────────────────────────────────┐
   IP cameras /  │  CameraStream (one thread per camera)                 │
   NVR channels ─┼─ RTSP ─► FFmpeg grab/decode ─► latest-frame slot       │
                 └───────────────┬──────────────────────────────────────┘
                                 │ newest frame only (no stale queue)
                 ┌───────────────▼──────────────────────────────────────┐
                 │  PipelineWorker (one thread per camera)               │
                 │   focus-crop ─► YOLOv8 detect ─► ByteTrack ─► classify│
                 │   ─► slot occupancy ─► line counting ─► alert engine  │
                 │   ─► async plate OCR (thread pool)                    │
                 └───────────────┬──────────────────────────────────────┘
             overlay data (boxes, IDs, counts, flags) + events/alerts
                                 │
        ┌────────────────────────┼───────────────────────────┐
        ▼                        ▼                             ▼
   MongoDB (events,        Flask web app  ◄── WebSocket ──►  Browser
   alerts, blacklist,     (auth, RBAC, REST,                 (dashboard,
   notifications,          MJPEG/overlay push)                overlays, bell,
   messages, users)                                           centre alerts)
```

- **Capture and inference are separate threads per camera.** Capture always
  keeps the freshest frame; inference runs at a capped FPS so slow CPU inference
  never stalls the video.
- **Data layer is swappable.** `app/database/__init__.py` selects the backend
  from `DB_BACKEND` — MongoDB by default (`mongo_db.py`), PostgreSQL as an
  alternative (`db.py`). Both expose identical function names and return shapes,
  so nothing else in the app changes.
- **Streaming has two modes** (see [Streaming modes](#streaming-modes)):
  MJPEG-over-WebSocket by default; optional MediaMTX + WebRTC to offload encoding.

---

## Technology stack

| Layer | Choice |
|---|---|
| Language / runtime | **Python 3.12** (Ultralytics supports 3.9–3.12 only) |
| Web framework | Flask 3.1, flask-sock (WebSockets), simple-websocket |
| Detection / tracking | Ultralytics 8.4 (YOLOv8n / YOLOv8s), ByteTrack & BoT-SORT |
| Optional masks | FastSAM (GPU tiers only) |
| Plate OCR | EasyOCR (+ scipy, scikit-image, Pillow, Shapely, pyclipper, python-bidi) |
| Vision / arrays | OpenCV (`opencv-python`) 4.13, NumPy ≥ 2.0 |
| Database | **MongoDB** (`pymongo`); PostgreSQL alternative (`psycopg2-binary`) |
| Email | Python `smtplib` (STARTTLS/SSL) |
| Video transport | FFmpeg (RTSP decode); optional **MediaMTX** for WebRTC |
| Hardware profiling | `psutil`, `torch` |
| Packaging | PyInstaller (Windows `.exe`) |

---

## Prerequisites

1. **Python 3.12** (`py -3.12 --version` on Windows, `python3.12 --version` elsewhere).
2. **FFmpeg** on `PATH` — used for low-latency RTSP decode.
   - Windows: <https://www.gyan.dev/ffmpeg/builds/> (add the `bin` folder to PATH)
   - macOS: `brew install ffmpeg`
   - Linux: `sudo apt install ffmpeg`
   - Verify: `ffmpeg -version` prints a version.
3. **MongoDB Community Server** running locally (default `mongodb://localhost:27017/`).
   - Download: <https://www.mongodb.com/try/download/community>
   - During install, tick **"Install MongoDB as a Service"** so it starts on boot.
   - Verify: `Get-Service MongoDB` (Windows) shows **Running**; MongoDB Compass
     connects to `mongodb://localhost:27017/`.
   - *(A cloud MongoDB Atlas URI also works — just point `MONGODB_URI` at it.)*
4. **IP cameras or an NVR** reachable on the network, exposing RTSP.
5. *(Optional)* an **NVIDIA GPU + CUDA** for higher-resolution, faster detection —
   only usable if the CUDA build of PyTorch is installed (see below).

---

## Installation (from source)

The install order matters. Follow it exactly.

```bash
# 1. Create and activate a virtual environment (Python 3.12)
#    Windows:
py -3.12 -m venv parking
parking\Scripts\activate
#    Linux/macOS:
python3.12 -m venv parking
source parking/bin/activate

# 2. Upgrade pip
python -m pip install --upgrade pip

# 3. Install PyTorch + torchvision FIRST, as their own command.
#    Pick ONE index depending on hardware. Installing torch first means
#    ultralytics and easyocr find it already satisfied and don't pull the
#    (GPU) default that drags in several GB of unused CUDA libraries.
#
#    CPU-only (smallest, ~2 GB) — also runs fine, just falls back to CPU:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
#    NVIDIA GPU (~5 GB; still runs on CPU machines, auto-falls back):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# 4. Install EasyOCR WITHOUT its dependencies, then let requirements.txt add
#    the real ones. easyocr normally pulls opencv-python-headless, which
#    collides with opencv-python (same `cv2` namespace) and causes silent
#    version conflicts. opencv-python alone already covers easyocr's cv2 use.
pip install easyocr --no-deps

# 5. Install everything else
pip install -r requirements.txt

# 6. Install the MongoDB driver
pip install pymongo dnspython
```

> **Why torch and easyocr are special:** these two caveats are the most common
> cause of a broken environment. If you skip step 3, a CPU box silently gets a
> multi-GB CUDA build; if you skip step 4's `--no-deps`, you end up with two
> conflicting OpenCV builds. Both are documented at the top of
> `requirements.txt`.

### Model weights

Three model files live at the project root and are loaded at startup depending
on the hardware tier:

- `yolov8n.pt` — YOLOv8 nano (CPU tiers)
- `yolov8s.pt` — YOLOv8 small (GPU tiers; not committed — Ultralytics
  auto-downloads it on first GPU run)
- `yolov8n.onnx` — ONNX export of nano (optional faster CPU path)
- `FastSAM-s.pt` — segmentation masks (GPU-high tier only)

`yolov8n.pt` and `FastSAM-s.pt` are included. On first run Ultralytics will
fetch any missing weight it needs.

---

## Configuration (`.env`)

Create a `.env` file in the project root (already git-ignored — it holds a
password). Format is `KEY=value`, one per line, **no quotes, not shell commands**.
A built-in loader (`app/config/env_loader.py`) reads it before any setting is
evaluated and will even auto-repair `setx`/`export`-style lines.

```ini
# --- SMTP (password-reset email) ---
SMTP_HOST=smtp.gmail.com
SMTP_PORT=587
SMTP_USER=you@example.com
SMTP_PASSWORD=your-app-password          # Gmail: a 16-char App Password, NOT your login password
SMTP_FROM=Parking System <you@example.com>

# --- Password-recovery addresses (per account) ---
# The ONLY address a reset code is sent to for each account. Editable in the
# admin Privacy page at runtime; these are the defaults.
USER_EMAIL=user-recovery@example.com
ADMIN_EMAIL=admin-recovery@example.com

# --- One-time reset code behaviour ---
OTP_TTL_SECONDS=120          # code lifetime (2 min)
OTP_RESEND_COOLDOWN=30       # min seconds between resends
OTP_MAX_ATTEMPTS=5           # wrong-guess cap before the code is voided
MIN_PASSWORD_LENGTH=8

# --- Database ---
MONGODB_URI=mongodb://localhost:27017/
# MONGODB_DATABASE=parking   # optional, defaults to "parking"
# DB_BACKEND=mongodb         # or "postgres"

# --- Optional overrides (all have sane defaults) ---
# MEDIAMTX_ENABLED=1
# DENSE_CAM_IDS=cam_camera_4
# PLATE_OCR_MAX_SPEED_PX=60
# CAPTURE_DECODE_FPS=15
# FFMPEG_READ_TIMEOUT_US=5000000
# PARKING_TIER=cpu_high      # force a hardware tier
```

> **Gmail SMTP:** enable 2-Step Verification, then create an **App Password**
> and use that as `SMTP_PASSWORD`. A normal account password is rejected. App
> Passwords are shown with spaces (`abcd efgh ijkl mnop`); spaces are stripped
> automatically.

---

## Running

```bash
python run.py
```

On startup it prints the detected hardware tier, model, device, and the URL:

```
Hardware tier : cpu_high
Detected      : CPU (this build has CPU-only PyTorch...), 8 cores, 16GB RAM
Running       : .../yolov8n.pt @ 640px on cpu, tracker .../bytetrack_lowfps.yaml
Dashboard running at http://localhost:8000
```

Open **`http://localhost:8000`** locally, or `http://<machine-ip>:8000` from
another device on the same network (the server binds `0.0.0.0:8000`).

You should see in the log:
```
MongoDB connected: mongodb://localhost:27017 (database: parking)
MongoDB indexes ensured
```

---

## Accounts & login

Two fixed accounts are built in (`app/auth/users.py`); passwords are salted
SHA-256 hashes, never plaintext. Changed passwords and recovery emails persist
to MongoDB and survive restarts.

| Role  | Login page      | Username     | Password   |
|-------|-----------------|--------------|------------|
| User  | `/login`        | `nissi`      | `nissi123` |
| Admin | `/admin_login`  | `nissiadmin` | `nissi123` |

- Admins **must** use the Admin Login page; the User login refuses admin
  credentials.
- Sessions last **8 hours** of inactivity (`SESSION_LIFETIME_SECONDS`).
- The session signing key is generated once and saved to
  `data/secret_key.txt` — deleting it invalidates all sessions.

---

## Feature guide

### Cameras
- **Add/edit/remove** cameras from the dashboard ("+"), stored in
  `app/config/cameras.json` (the seed list in `settings.py` is used only on
  first run). Each entry is `{id, name, url, enabled}`.
- **Sources supported:** NVR channel URLs
  (`rtsp://user:pass@nvr-ip/cam/realmonitor?channel=N&subtype=M`), direct-IP
  camera RTSP (`rtsp://user:pass@cam-ip:554/...`), HTTP/MJPEG cameras, and USB
  (`0`). Each source type gets appropriate FFmpeg options automatically.

### Counting line editor
1. Open a camera page → click the yellow line.
2. Choose **Horizontal** (drags up/down) or **Vertical** (drags left/right).
3. Drag, then **Save position**. Persists to `app/config/lines.json`, applies
   live. A vehicle crossing it increments In/Out.

### Parking slots
- Camera page → **Define parking slots** → click 3+ points around a bay → **Save
  slot**. Persists to `app/config/slots.json`. Each slot shows OCCUPIED/FREE;
  a vehicle whose footprint mostly covers a slot marks it occupied (works even
  when the vehicle box is larger than the slot).

### Focus / exclusion zones
- Camera page → masks editor (`/masks/<cam_id>`). Draw an **include** (focus)
  zone — only that area is processed (the frame is cropped to it, which also
  speeds up detection and gives small vehicles more pixels) — or an **exclude**
  zone (never processed). Persists to `app/config/masks.json`.

### Alerts
- **System Alerts** (`/alerts`) with filters (type, plate, date range).
- **Mis-parking** (`/alerts/misparking`), **Blacklist alerts**
  (`/alerts/blacklist`).
- A **blacklisted vehicle** on camera → critical alert + a red centre-screen
  modal on both User and Admin dashboards + a bell notification + a saved
  snapshot.

### Blacklist
- **Admin** → **Add Blacklist** (plate, driver, type, reason, photo) or add
  directly from a live track.
- **User** → **Request Blacklist**; the Admin sees the request as a toast with
  ✓/✗ and in **Manage Blacklist** (`/blacklist`, with search + Active/Removed/All
  filter). Accepting adds the vehicle; the User is notified.
- **Manage Blacklist** lists entries with a delete (admin only).

### User ↔ Admin messages
- Inside the blacklist-request area, a message box lets a User send a question;
  the Admin reads it and replies; the reply returns to the User's bell.

### Privacy (Admin)
- `/privacy` — the Admin sets the fixed **recovery email** for the User account
  and the Admin account. Forgot-password only proceeds for an email that matches
  the registered address; otherwise it shows *"The email does not exist"*.

### Forgot password
- `/forgot-password` (linked under each login's password box): enter the
  registered email → 6-digit code by email (2-min countdown, resend) → set a new
  password (and optionally a new username).

---

## Configuration files

All under `app/config/` and safe to edit or delete (they regenerate/seed):

| File | Purpose |
|---|---|
| `cameras.json` | Live camera list `{id, name, url, enabled}` (source of truth after first run). |
| `lines.json` | Per-camera counting line `{orientation, position}` (position is a 0–1 fraction). |
| `slots.json` | Per-camera parking-slot polygons (points are 0–1 fractions). |
| `masks.json` | Per-camera focus/exclusion zones `{id, type: include\|exclude, points}`. |
| `bytetrack_lowfps.yaml` | ByteTrack tuned for low CPU frame rates (auto-selected on `cpu_*` tiers). |
| `settings.py` | All runtime settings (below). |
| `hardware.py` | Startup hardware profiling → tier. |
| `env_loader.py` | Loads `.env` into the environment. |

---

## Settings reference

Key values in `app/config/settings.py` (most are also `.env`-overridable):

| Setting | Default | Meaning |
|---|---|---|
| `HOST` / `PORT` / `DEBUG` | `0.0.0.0` / `8000` / `False` | Flask bind + debug. |
| `SESSION_LIFETIME_SECONDS` | `28800` | 8-hour session. |
| `DB_BACKEND` | `mongodb` | `mongodb` or `postgres`. |
| `MONGODB_URI` / `MONGODB_DATABASE` | `mongodb://localhost:27017/` / `parking` | DB connection. |
| `DETECTION_FPS` | `15` | Max inference rate per camera. |
| `CAPTURE_DECODE_FPS` | `15` | Decode rate; packets are demuxed faster but decoded only this often (CPU saving). |
| `STREAM_PUSH_FPS` | `15` | Browser push rate (MJPEG path). |
| `STREAM_MAX_WIDTH` | `1280` | Display width; overlay is drawn at this size (crisp boxes). |
| `JPEG_QUALITY` | `95` | MJPEG-path encode quality. |
| `CONFIDENCE_THRESHOLD` | `0.25` | Detection confidence (normal cameras). |
| `DENSE_CONFIDENCE` | `0.20` | Confidence on dense cameras. |
| `DENSE_CAM_IDS` | `cam_camera_4` | Cameras that use tiled inference for crowded lots. |
| `NMS_IOU_THRESHOLD` / `AGNOSTIC_NMS` | `0.65` / `False` | Class-aware NMS that keeps adjacent vehicles separate. |
| `MAX_DETECTIONS` | `300` | Cap per frame (100+ bikes). |
| `PLATE_OCR_MAX_SPEED_PX` | `60` | Read plates on vehicles slower than this (0 = stationary only). |
| `SLOT_OCCUPANCY_FRACTION` | `0.30` | Coverage to mark a slot occupied. |
| `MISPARK_ALERT_COOLDOWN_SECONDS` | `5` | Base cooldown; repeats back off exponentially. |
| `MISPARK_ZONE_CONTAINMENT` | `0.9` | Footprint fraction inside the focus zone to count as parked. |
| `MEDIAMTX_ENABLED` | `False` | Turn on WebRTC streaming (see below). |
| `FFMPEG_READ_TIMEOUT_US` | `5000000` | RTSP read timeout (fixes 30-s freezes on dead streams). |
| `OTP_TTL_SECONDS` etc. | see `.env` | Password-reset code behaviour. |

---

## Hardware auto-tiering

At startup `app/config/hardware.py` profiles the machine and picks a tier. One
build runs everywhere; a laptop and an RTX workstation each get settings matched
to what they can sustain.

| Tier | Condition | Model | imgsz | Dense imgsz | Tracker | FastSAM | FP16 | OCR GPU |
|---|---|---|---|---|---|---|---|---|
| `gpu_high` | CUDA, ≥6 GB VRAM | yolov8s | 960 | 1280 | BoT-SORT | ✅ | ✅ | ✅ |
| `gpu_std` | CUDA, <6 GB VRAM | yolov8s | 640 | 960 | BoT-SORT | ❌ | ✅ | ✅ |
| `mps` | Apple Silicon | yolov8s | 640 | 960 | BoT-SORT | ❌ | ❌ | ❌ |
| `cpu_high` | ≥8 cores, ≥16 GB RAM | yolov8n | 640 | 960 | ByteTrack | ❌ | ❌ | ❌ |
| `cpu_low` | anything less | yolov8n | 480 | 640 | ByteTrack | ❌ | ❌ | ❌ |

- On `cpu_*` tiers a low-FPS-tuned tracker (`bytetrack_lowfps.yaml`) is
  auto-selected so slow frame rates don't renumber vehicles.
- **A CPU-only PyTorch build reports no CUDA even on a machine with an NVIDIA
  card.** To use a GPU, install the CUDA torch build (step 3 above).
- Force a tier with `PARKING_TIER=cpu_low|cpu_high|gpu_std|gpu_high|mps` (only
  onto hardware that can actually run it).

---

## Database (MongoDB) data model

Database `parking` (configurable). IDs are sequential integers issued from a
`counters` collection (so they work in URLs and templates); Mongo's `_id` is
never exposed. `init_db()` creates the indexes at startup.

| Collection | Holds |
|---|---|
| `vehicle_events` | Entry/exit crossings `{cam_id, track_id, event_type, vehicle_type, timestamp}`. |
| `blacklist_vehicles` | Blacklisted vehicles `{vehicle_number, vehicle_type, driver_name, reason, photo_filenames, status, created_by, created_at}`. |
| `blacklist_requests` | User requests awaiting admin action `{vehicle_number, driver_name, reason, photo_filename, status, created_by}`. |
| `alerts` | All alerts `{alert_type, cam_id, vehicle_number, vehicle_type, message, severity, snapshot_filename, status, created_at}`. `alert_type` ∈ irregular_parking, blacklist, door_open. |
| `misparking_logs` | Mis-parking records `{cam_id, vehicle_type, misparking_type, snapshot_filename, slot_id, timestamp}`. |
| `notification_logs` | Bell/toast notifications `{type, message, link, is_read, timestamp}`. |
| `messages` / `user_messages` | User↔admin message threads (text, reply, unread flags). |
| `user_credentials` | Persisted password-hash + recovery-email overrides per account. |
| `password_resets` | Hashed one-time codes `{code_hash, email, expires_at, attempts, verified}`. |
| `counters` | Sequential-ID source per collection. |

> **Note:** writes never raise — a DB blip is logged and returns a falsy value
> that routes report honestly, so the detection pipeline can't be killed by a
> database hiccup.

---

## HTTP & WebSocket API reference

Pages (HTML): `/login`, `/admin_login`, `/logout`, `/` (redirect),
`/admin/dashboard`, `/user/dashboard`, `/camera/<cam_id>`, `/slots/<cam_id>`,
`/masks/<cam_id>`, `/alerts`, `/alerts/misparking`, `/alerts/blacklist`,
`/blacklist`, `/blacklist/add`, `/blacklist/request`, `/privacy`,
`/forgot-password`.

REST (JSON):

| Method & path | Purpose |
|---|---|
| `POST /api/forgot-password/send-otp` \| `/verify-otp` \| `/reset` | Password-reset flow. |
| `GET/POST /api/cameras`, `PUT/DELETE /api/cameras/<id>` | Manage cameras. |
| `GET /api/status`, `/api/stats`, `/api/events` | System/stats/event feeds. |
| `GET /api/notifications`, `POST /api/notifications/<id>/read` | Bell feed. |
| `POST /api/blacklist` | Admin add. |
| `POST /api/blacklist/request` \| `/request_from_track` | User request. |
| `POST /api/blacklist/from_track` | Add from a live track. |
| `POST /api/blacklist/request/<id>/<accept\|reject>` | Admin decision. |
| `DELETE /api/blacklist/<id>` | Remove entry. |
| `GET /api/live/vehicles/<cam_id>` | Live tracks for the "add from stream" UI. |
| `POST /api/privacy/emails` | Set recovery emails. |
| `POST /api/blacklist/user-message`, `GET .../user-messages`, `POST .../user-message/<id>/reply` | Messaging. |
| `GET/POST/DELETE /api/slots/<cam_id>[/...]`, `.../clear` | Slots. |
| `GET/POST/DELETE /api/masks/<cam_id>[/<mask_id>]` | Zones. |
| `GET/POST /api/lines[/<cam_id>]` | Counting lines. |
| `GET /api/snapshot/<cam_id>`, `GET /api/stream_config/<cam_id>` | Snapshot / stream mode. |
| `GET /media/snapshots/<file>`, `/media/blacklist_photos/<file>` | Stored media. |

WebSocket: `/ws/stream/<cam_id>` (MJPEG frames), `/ws/overlay/<cam_id>` (box
geometry for the WebRTC path), `/ws/notifications` (live bell/toast/centre-alert).

---

## Streaming modes

**Default — MJPEG over WebSocket.** The server draws overlays onto the frame,
resizes to `STREAM_MAX_WIDTH`, JPEG-encodes, and pushes to the browser `<img>`.
Simple, no extra software.

**Optional — MediaMTX + WebRTC.** MediaMTX holds the single connection to each
camera and fans out compressed video; the browser hardware-decodes it into a
`<video>` and draws boxes on a `<canvas>` from `/ws/overlay`. This removes the
per-client JPEG encode/decode. Enable it:

```bash
python run.py --write-mediamtx-config     # regenerate mediamtx.yml from cameras.json
mediamtx mediamtx.yml                       # start MediaMTX (separate binary)
# then run the app with MEDIAMTX_ENABLED=1
```

See `MEDIAMTX.md` for the full before/after and the sub-stream preview details.

---

## Building the Windows `.exe`

PyInstaller spec is `parking-system.spec`; version metadata is `version.txt`.

```bash
pip install pyinstaller
pyinstaller --noconfirm --clean parking-system.spec
# → dist/parking-system.exe
```

The spec bundles `templates/`, `static/`, `yolov8n.pt`, `yolov8n.onnx`,
`FastSAM-s.pt`, and collects Ultralytics/torch data. When frozen, writable
state (config JSON, `data/`, secret key) is anchored beside the `.exe`, not in
the temp unpack dir, so it survives restarts. Ship a `.env` next to the `.exe`
for SMTP/DB config.

---

## Project structure

```
parking-system/
├── run.py                       # entry point (python run.py)
├── requirements.txt             # deps + the torch/easyocr install caveats
├── .env                         # SMTP, recovery emails, DB URI (git-ignored)
├── parking-system.spec          # PyInstaller build
├── version.txt                  # Windows .exe version resource
├── mediamtx.yml                 # generated MediaMTX config (optional)
├── MEDIAMTX.md                  # WebRTC streaming guide
├── yolov8n.pt / yolov8n.onnx / FastSAM-s.pt   # model weights
├── app/
│   ├── main.py                  # Flask app: routes, RBAC, websockets
│   ├── auth/
│   │   ├── users.py             # accounts, hashing, rename, recovery email
│   │   ├── decorators.py        # @login_required / @admin_required
│   │   ├── mailer.py            # SMTP send (STARTTLS/SSL, Gmail App Password)
│   │   └── password_reset.py    # hashed OTP store, attempts/expiry/rate-limit
│   ├── cameras/
│   │   ├── camera_stream.py     # RTSP/NVR/USB capture (grab/decode split, backoff)
│   │   ├── camera_registry.py   # cameras.json CRUD
│   │   └── mediamtx.py          # MediaMTX config + WHEP/sub-stream URLs
│   ├── config/
│   │   ├── settings.py          # all runtime settings
│   │   ├── hardware.py          # startup tier detection
│   │   ├── env_loader.py        # .env loader
│   │   ├── bytetrack_lowfps.yaml
│   │   └── cameras/lines/slots/masks.json
│   ├── detection/
│   │   ├── pipeline.py          # per-camera worker: detect→track→count→alert→OCR, overlay draw
│   │   ├── vehicle_detector.py  # YOLO+ByteTrack per camera, NMS, container-box suppression
│   │   ├── vehicle_classifier.py# COCO → Car/Bike/Auto/Van/Bus/Truck/Heavy + colours
│   │   ├── plate_reader.py      # EasyOCR: localise → validate → vote
│   │   ├── slot_manager.py      # slot polygons + occupancy
│   │   ├── line_manager.py      # counting-line config
│   │   └── mask_manager.py      # focus/exclusion zones + crop ROI
│   ├── tracking/
│   │   ├── vehicle_tracker.py   # line-crossing entry/exit on top of track IDs
│   │   └── iou_tracker.py
│   ├── alerts/alert_engine.py   # mis-parking, blacklist, door-open, snapshots, backoff
│   ├── notifications/notification_service.py  # bell + live websocket fan-out
│   └── database/
│       ├── __init__.py          # backend switch (DB_BACKEND)
│       ├── mongo_db.py          # MongoDB implementation (default)
│       └── db.py                # PostgreSQL implementation (alternative)
├── templates/                   # Jinja pages (_sidebar.html shared) + editors
├── static/
│   ├── css/app.css
│   └── js/  app.js, camera_view.js, webrtc_view.js, notifications.js,
│            live_blacklist.js, snapshot_viewer.js
└── data/                        # secret_key.txt, alert_snapshots/, uploads
```

> `cloud/`, `edge/`, and `frontend/` are separate experimental components and
> are **not** part of the runnable desktop app described here.

---

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `MongoDB connected` never prints; blacklist/alerts silently do nothing | MongoDB isn't running. Start the service (`Get-Service MongoDB`) or fix `MONGODB_URI`. |
| Password-reset email never arrives | SMTP unconfigured or wrong. For Gmail use an **App Password**, not your login password. Check the log for the exact SMTP error. |
| A camera shows "Stream timeout ... 30000ms" then reconnects | Dead NVR channel / wrong URL. `FFMPEG_READ_TIMEOUT_US` now fails fast (~5 s); verify the channel is live. |
| Video stutters | CPU-bound (no GPU). It decodes at `CAPTURE_DECODE_FPS` and infers at `DETECTION_FPS`; a GPU torch build is the real fix. |
| GPU present but tier is `cpu_*` | CPU-only PyTorch is installed. Reinstall the CUDA build (install step 3). |
| Boxes look thick/broken | Ensure `STREAM_MAX_WIDTH` matches the display; overlays are drawn at that width as 1-px lines. |
| Few bikes detected in a packed lot | Add the camera id to `DENSE_CAM_IDS` and/or draw a focus zone so the frame is cropped to the lot. |
| `ffmpeg: command not found` | FFmpeg isn't on PATH (prerequisite 2). |
| Install pulls multi-GB CUDA on a CPU box | You skipped install step 3 (torch CPU build first). |

---

*Parking System v1.0 — AI vehicle detection and parking management.*
"# parking_system" 
#   s m a r t - p a r k i n g - s y s t e m  
 