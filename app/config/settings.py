"""
Central configuration for the parking system.
Edit camera URLs, detection rate, and device (cpu/cuda) here.
"""
import os
import secrets
import sys

# Writable state (database, cameras.json/lines.json/slots.json, uploaded
# blacklist photos) must NOT live in the bundle: when frozen, __file__ points
# into PyInstaller's temp unpack dir, which is deleted on exit -- the DB and
# every camera the operator added would silently disappear on restart. So when
# frozen, anchor writable state to the folder holding the .exe instead.
if getattr(sys, "frozen", False):
    BASE_DIR = os.path.dirname(sys.executable)
else:
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Load .env BEFORE any os.environ.get() below runs, or the file's values would
# arrive too late to affect the settings defined in this module.
from app.config.env_loader import load_env as _load_env
_load_env(os.path.join(BASE_DIR, ".env"))

# ---------------------------------------------------------------------------
# CAMERAS
# ---------------------------------------------------------------------------
# IMPORTANT (Batch C change): this list is now used ONLY as the one-time
# seed for app/config/cameras.json the very first time the app runs. After
# that, cameras.json is the real source of truth, managed via the "+ Add
# Camera" button on the dashboard (see app/cameras/camera_registry.py).
# Editing this list after first run has no effect — use the UI instead, or
# delete app/config/cameras.json to force re-seeding from here.
CAMERAS = [
    {
        "id": "cam1",
        "name": "Camera 1",
        "url": "rtsp://Admin:Admin@123@192.168.0.10/cam/realmonitor?channel=36&subtype=0",
    },
    {
        "id": "cam2",
        "name": "Camera 2",
        "url": "rtsp://Admin:Admin@123@192.168.0.10/cam/realmonitor?channel=34&subtype=0",
    },
]

# ---------------------------------------------------------------------------
# LATENCY / STREAMING
# ---------------------------------------------------------------------------
# FFmpeg capture options, applied per-stream (see camera_stream._open).
#
#   rtsp_transport=tcp  -- reliable delivery; UDP drops packets on most cheap
#                          NVRs and produces smeared/torn frames.
#   fflags=nobuffer, flags=low_delay, max_delay=0, analyzeduration/probesize
#                       -- keep the decoder from buffering ahead, so a frame we
#                          read is the LATEST one, not one from two seconds ago.
#   timeout             -- READ timeout in MICROSECONDS. Without it, a dead NVR
#                          channel or unplugged camera froze the capture thread
#                          for ~30s per attempt (visible as the repeated
#                          "Stream timeout triggered after 30042ms" in the log).
#                          5s means a dead source is noticed and reconnected
#                          six times faster.
#   reconnect*          -- let FFmpeg itself recover a brief drop without a full
#                          teardown, which is quicker than our own reconnect.
FFMPEG_READ_TIMEOUT_US = int(os.environ.get("FFMPEG_READ_TIMEOUT_US", "5000000"))

FFMPEG_RTSP_OPTIONS = (
    "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay|max_delay;0"
    "|analyzeduration;0|probesize;32"
    f"|timeout;{FFMPEG_READ_TIMEOUT_US}"
    "|reconnect;1|reconnect_streamed;1|reconnect_delay_max;2"
)

# HTTP/MJPEG cameras (some direct-IP cameras expose one) do not take the RTSP
# transport flags, so they get a slimmer option set.
FFMPEG_HTTP_OPTIONS = (
    f"fflags;nobuffer|flags;low_delay|timeout;{FFMPEG_READ_TIMEOUT_US}"
    "|reconnect;1|reconnect_streamed;1|reconnect_delay_max;2"
)

# Still set a global default so any capture opened without the per-stream helper
# is at least sane.
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", FFMPEG_RTSP_OPTIONS)

# Decode frames at this rate, not the camera's full native FPS. The capture
# thread DEMUXES every packet (cheap, keeps the stream current) but only DECODES
# up to this many frames per second -- decode is the expensive part, and neither
# detection nor the browser preview needs more than this. On a CPU-only box this
# is a large saving that goes straight into smoother video. Matched to the
# faster of detection / display so both still get fresh frames.
CAPTURE_DECODE_FPS = int(os.environ.get("CAPTURE_DECODE_FPS", "15"))

# ---------------------------------------------------------------------------
# MEDIAMTX / WEBRTC
# ---------------------------------------------------------------------------
# MediaMTX sits between the cameras and everything that consumes them: it holds
# ONE RTSP connection per camera and republishes to the detection pipeline (over
# local RTSP) and to browsers (over WebRTC). The browser then plays compressed
# video directly and draws boxes on a canvas, which removes the per-client JPEG
# encode/decode the MJPEG path needs. See app/cameras/mediamtx.py.
#
# MediaMTX is a separate binary and is NOT bundled. With it absent or stopped,
# the app falls back to direct RTSP + MJPEG automatically.
MEDIAMTX_ENABLED = os.environ.get("MEDIAMTX_ENABLED", "0") == "1"

# Where the SERVER reaches MediaMTX (same machine by default).
MEDIAMTX_HOST = os.environ.get("MEDIAMTX_HOST", "127.0.0.1")

# Where the BROWSER reaches MediaMTX. Must be set to this machine's LAN IP or
# hostname when the dashboard is opened from another device -- "127.0.0.1"
# would resolve to the viewer's own machine.
MEDIAMTX_PUBLIC_HOST = os.environ.get("MEDIAMTX_PUBLIC_HOST", "")

MEDIAMTX_RTSP_PORT = int(os.environ.get("MEDIAMTX_RTSP_PORT", "8554"))
MEDIAMTX_WEBRTC_PORT = int(os.environ.get("MEDIAMTX_WEBRTC_PORT", "8889"))

MEDIAMTX_CONFIG_PATH = os.path.join(BASE_DIR, "mediamtx.yml")

# Serve the browser preview from the camera's low-res sub-stream (subtype=1)
# instead of the full-resolution main stream. The preview is a page-sized
# <video> with overlays drawn on a canvas above it, so main-stream pixels are
# wasted there -- and decoding them competes with YOLO for the same CPU.
# Detection continues to read the main stream, so accuracy is unaffected.
MEDIAMTX_PREVIEW_SUBSTREAM = True

# How often the overlay websocket pushes box geometry to each viewer. The video
# itself flows at full frame rate over WebRTC; this only carries the boxes, and
# detection runs at DETECTION_FPS anyway, so pushing faster just wastes cycles.
OVERLAY_PUSH_FPS = 12

# JPEG quality for the live MJPEG-over-WebSocket push (lower = smaller = faster
# network, but lower visual quality). Only used on the fallback path.
JPEG_QUALITY = 95

# Max width we resize frames to before sending to browser (reduces encode +
# network time). Detection still runs on the original resolution frame, only
# the *display* frame is resized.
STREAM_MAX_WIDTH = 1280

# Target push rate to the browser per camera (frames per second). The camera's
# own native fps may be lower; we never push faster than the camera delivers.
STREAM_PUSH_FPS = 15

# ---------------------------------------------------------------------------
# AI DETECTION + TRACKING
# ---------------------------------------------------------------------------
# Hardware auto-detection: CUDA > MPS > CPU, then tiered by VRAM / cores / RAM
# so a high-spec machine actually spends its headroom (bigger model, higher
# inference resolution, mask centroids) instead of running the CPU profile.
# See app/config/hardware.py. Override the tier with PARKING_TIER=cpu_low etc.
from app.config.hardware import PROFILE as _PROFILE, resource_path

DEVICE = _PROFILE["device"]
HW_TIER = _PROFILE["tier"]
HW_NOTE = _PROFILE["note"]

# Half precision (FP16) roughly doubles throughput on CUDA; meaningless on CPU.
USE_HALF = _PROFILE["use_half"]

# FastSAM pixel-accurate mask centroids — only affordable on a strong GPU.
USE_FASTSAM = _PROFILE["use_fastsam"]

# Model scales with the tier: yolov8s where there's headroom, nano on CPU.
# resource_path keeps this working inside the frozen .exe, where the weights
# are unpacked beside the binary rather than in the working directory.
MODEL_PATH = resource_path(_PROFILE["model"])
FASTSAM_PATH = resource_path("FastSAM-s.pt")

# Detection confidence threshold — lowered for crowded scenes so occluded
# bikes and distant vehicles are still detected reliably.
CONFIDENCE_THRESHOLD = 0.25   # normal cameras
TRUCK_CONFIDENCE_THRESHOLD = 0.35  # Require higher confidence for truck class (7) to prevent false positives on pipes & structures


# Non-max suppression IoU.
#
# NMS DROPS a box when its IoU with a stronger box is GREATER than this value,
# so a LOWER threshold suppresses MORE boxes. The previous value of 0.40 was
# set with a comment claiming it kept touching vehicles separate; it did the
# exact opposite. Two vehicles parked side by side easily exceed 0.40 IoU on
# their axis-aligned boxes at an angled camera view, so one was deleted and the
# pair rendered as a single bounding box.
#
# In a car park, overlapping same-class boxes are usually GENUINELY DIFFERENT
# VEHICLES rather than duplicate detections, so suppression must be reluctant.
NMS_IOU_THRESHOLD = 0.65

# Max simultaneous detections per frame.
# 300 handles dense 100+ bike parking lots without dropping any detections.
MAX_DETECTIONS = 300

# Agnostic NMS: when True, all classes compete in ONE suppression group, so a
# car can delete the bike parked beside it. That is the wrong behaviour for
# mixed parking scenes (the old comment claimed the reverse). Class-aware NMS
# keeps a bike and an adjacent car as two separate detections.
AGNOSTIC_NMS = False

# Adaptive detection FPS: Push higher since the nano model processes frames rapidly.
# Detection frame rate CEILING, not a target. The loop sleeps to avoid
# exceeding it; it cannot make inference faster than the hardware allows.
#
# 30 was pointless here: a single 640px inference takes ~270ms on this CPU
# (~3.7 FPS), so the cap never engaged and the loop simply ran flat out,
# consuming every spare core and starving the video encode that feeds the
# browser -- which is what made the stream stutter. Capping at 15 leaves
# headroom for streaming on a machine fast enough to reach it, and changes
# nothing on a machine that cannot.
DETECTION_FPS = 15

# Input resolution, set by the hardware tier: 480 on a low-spec CPU box to hold
# latency down, up to 960 on a >=6GB-VRAM GPU for small-object accuracy.
DETECTION_INPUT_WIDTH = _PROFILE["imgsz"]

# COCO class ids that correspond to vehicles (used as a pre-filter before our
# own finer-grained classification logic in detection/vehicle_detector.py)
# 1=bicycle 2=car 3=motorcycle 5=bus 7=truck
# NOTE: 0=person is intentionally NOT included here for the detector's own
# vehicle classification, but IS used separately by the tracker to detect
# "scooter being pushed by a person" cases (see vehicle_tracker.py).
VEHICLE_COCO_CLASSES = [1, 2, 3, 5, 7]
PERSON_COCO_CLASS = 0

# ByteTrack — fast, motion-only matching, optimal for crowded parking where
# appearance changes are minimal (vehicles stay parked). BoT-SORT adds ReID
# but is heavier, so the tier picks it only when there's GPU headroom.
TRACKER_CONFIG = _PROFILE["tracker"]

# On CPU tiers detection runs at only a few FPS, and the stock tracker configs
# assume ~30. Their match_thresh of 0.8 cannot associate a vehicle that has
# moved for 300-800ms, so tracks were being renumbered constantly -- which made
# boxes jump, alerts repeat, and counts drift. See bytetrack_lowfps.yaml.
if HW_TIER.startswith("cpu"):
    _lowfps = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "bytetrack_lowfps.yaml")
    if os.path.exists(_lowfps):
        TRACKER_CONFIG = _lowfps


def _check_tracker_thresholds():
    """Warn if the tracker refuses to track what the detector reports.

    A new_track_thresh ABOVE the detection confidence creates a silent dead
    band: those vehicles are detected and drawn, but never receive a track id,
    and the line counter skips any detection without one. The visible symptom
    is boxes on screen with the in/out count stuck at zero -- with nothing in
    the log to explain it. Worth a loud warning rather than another hour of
    hunting.
    """
    try:
        import yaml
        with open(TRACKER_CONFIG) as fh:
            cfg = yaml.safe_load(fh) or {}
        spawn = float(cfg.get("new_track_thresh", 0))
        lowest_detect = min(CONFIDENCE_THRESHOLD, DENSE_CONFIDENCE)
        if spawn > lowest_detect:
            import logging
            logging.getLogger("settings").warning(
                "Tracker new_track_thresh (%.2f) is above the detection "
                "threshold (%.2f): vehicles scoring between them will be "
                "detected but never counted.", spawn, lowest_detect)
    except Exception:
        pass

# Track age: max consecutive missed frames before a track is dropped.
# 20 frames (~0.67s at 30fps) gives enough buffer for brief occlusions in
# dense bike parks while preventing lingering ghost boxes.
TRACK_BUFFER_FRAMES = 20

# Track confirmation: minimum consecutive detections before a track is counted.
# Reduced to 2 for crowded scenes so new arrivals are picked up quickly.
TRACK_MIN_HITS = 2

# ---------------------------------------------------------------------------
# DENSE CAMERA SETTINGS (for parking lot cameras with 40+ vehicles)
# ---------------------------------------------------------------------------
# Camera IDs that use tiled inference for high-density detection.
# Add any camera ID that covers a dense parking area.
# NOTE: these are LIVE camera ids from cameras.json, not the seed list at the
# top of this file. It previously said ["cam2"], an id from the original seed
# that no longer exists once cameras are managed through the dashboard -- so
# tiled inference and the lower dense confidence were being applied to NOTHING,
# and the real parking-lot camera ran in normal mode. That is why only a
# handful of a large bike row were being found.
DENSE_CAM_IDS: list[str] = os.environ.get(
    "DENSE_CAM_IDS", "").split(",")
DENSE_CAM_IDS = [c.strip() for c in DENSE_CAM_IDS if c.strip()]

# Confidence for dense cameras. Set to 0.20 as requested: low enough to keep
# small, part-occluded bikes at the back of a packed row, high enough that the
# detector is not reporting texture noise as vehicles. Below roughly 0.15 the
# false positives start creating tracks, which then generate their own alerts.
DENSE_CONFIDENCE = 0.20

# Higher input resolution for dense cameras (better small-object accuracy),
# also scaled by tier — up to 1280 where the GPU can sustain tiled inference.
DENSE_INPUT_WIDTH = _PROFILE["dense_imgsz"]

# ---------------------------------------------------------------------------
# VEHICLE CLASSIFICATION
# ---------------------------------------------------------------------------
# The project's vehicle type categories for display and logging.
VEHICLE_TYPES = [
    "Car",
    "Bike",
    "Auto Rickshaw",
    "Van",
    "Truck",
    "Bus",
    "Heavy Vehicle",
]

# --- Perspective correction -------------------------------------------------
# A fixed camera sees the same vehicle much smaller near the horizon than in the
# foreground, so size-based classification rules need depth correction before
# their thresholds mean anything. See detection/vehicle_classifier.py.

# Where the ground plane vanishes, as a fraction of frame height (0 = top).
# Anything above this line is treated as maximally distant. Raise it for a
# camera mounted low or aimed downward; lower it for a long, flat view.
PERSPECTIVE_HORIZON_Y = 0.35

# Floor on the scale multiplier. Without it, objects at the horizon divide by
# ~0 and their corrected area explodes.
PERSPECTIVE_MIN_SCALE = 0.25

# Ceiling on corrected area, as a further guard against that same division
# blowing a distant car past the Heavy Vehicle threshold.
PERSPECTIVE_MAX_NORMALIZED_AREA = 0.40

# --- Temporal type voting ---------------------------------------------------
# YOLO's class output for a single parked vehicle flickers between frames
# (car/truck/bus on consecutive frames is common at distance). Each track keeps
# a rolling ballot of its recent classifications and reports the winner, so the
# displayed type and any alert raised about it stay stable.
TYPE_VOTE_WINDOW = 15

# ---------------------------------------------------------------------------
# COUNTING LINES
# ---------------------------------------------------------------------------
# Each camera has one counting line, defined as a fraction of frame
# width/height (0.0-1.0) so it stays valid across different camera
# resolutions.
DEFAULT_LINE_ORIENTATION = "horizontal"
DEFAULT_LINE_POSITION = 0.5

LINES_CONFIG_PATH = os.path.join(BASE_DIR, "app", "config", "lines.json")

# Persisted, admin-editable camera list (see app/cameras/camera_registry.py).
CAMERAS_CONFIG_PATH = os.path.join(BASE_DIR, "app", "config", "cameras.json")

# ---------------------------------------------------------------------------
# DATABASE
# ---------------------------------------------------------------------------
DB_PATH = os.path.join(BASE_DIR, "data", "db", "parking.db")

# Postgres connection string. Was hardcoded inside db.py, which meant moving the
# database or changing the password required a code edit.
DATABASE_URL = os.environ.get(
    "DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/parking")

# --- Database backend -------------------------------------------------------
# "mongodb" (Atlas) or "postgres". The two backends expose identical function
# names and return shapes, so this switch is the only thing that changes.
DB_BACKEND = os.environ.get("DB_BACKEND", "mongodb").strip().lower()

# MongoDB connection string.
#
# Defaults to a LOCAL server, which is the right fit here: the cameras, the
# detection pipeline and the database all sit on one machine, so a local server
# keeps every write off the internet and removes the outage mode a cloud
# database would add. This is also the address MongoDB Compass connects to by
# default, so the GUI and the app see exactly the same data.
#
# For Atlas instead, set MONGODB_URI in the environment (never in this file --
# an Atlas URI embeds the database password and this file is committed):
#   mongodb+srv://user:pass@cluster0.xxxxx.mongodb.net/?retryWrites=true&w=majority
MONGODB_URI = os.environ.get("MONGODB_URI", "mongodb://localhost:27017/")

MONGODB_DATABASE = os.environ.get("MONGODB_DATABASE", "parking")

# Fail fast when Atlas is unreachable. The driver's 30s default would stall the
# detection pipeline on every write during a network outage.
MONGODB_TIMEOUT_MS = int(os.environ.get("MONGODB_TIMEOUT_MS", "5000"))

# ---------------------------------------------------------------------------
# SMTP (password-reset email)
# ---------------------------------------------------------------------------
# Read from the environment, never hardcoded: this file is committed, and an
# SMTP account that can send as your organisation is worth stealing.
#   setx SMTP_HOST "smtp.gmail.com"
#   setx SMTP_PORT "587"
#   setx SMTP_USER "you@example.com"
#   setx SMTP_PASSWORD "your-app-password"     (Gmail: an App Password)
SMTP_HOST = os.environ.get("SMTP_HOST", "")
SMTP_PORT = int(os.environ.get("SMTP_PORT", "587"))
SMTP_USER = os.environ.get("SMTP_USER", "")
SMTP_PASSWORD = os.environ.get("SMTP_PASSWORD", "")
SMTP_FROM = os.environ.get("SMTP_FROM", "")

# Port 587 uses STARTTLS; 465 uses implicit SSL. Either encrypts the password,
# so there is no plaintext option here on purpose.
SMTP_USE_SSL = os.environ.get("SMTP_USE_SSL", "").lower() in ("1", "true", "yes") \
    or SMTP_PORT == 465
SMTP_TIMEOUT = int(os.environ.get("SMTP_TIMEOUT", "20"))

# --- One-time reset codes ---------------------------------------------------
# Short enough to limit the window for an intercepted code, long enough for a
# person to fetch it from their inbox.
OTP_TTL_SECONDS = int(os.environ.get("OTP_TTL_SECONDS", "600"))     # 10 minutes
# A 6-digit code is only 10^6 combinations, so guesses must be capped.
OTP_MAX_ATTEMPTS = int(os.environ.get("OTP_MAX_ATTEMPTS", "5"))
# Stops the endpoint being used to flood an inbox or burn the SMTP quota.
OTP_RESEND_COOLDOWN = int(os.environ.get("OTP_RESEND_COOLDOWN", "60"))
# Rejects trivially guessable new passwords.
MIN_PASSWORD_LENGTH = int(os.environ.get("MIN_PASSWORD_LENGTH", "8"))

# ---------------------------------------------------------------------------
# SLOTS CONFIG FILE
# ---------------------------------------------------------------------------
SLOTS_CONFIG_PATH = os.path.join(BASE_DIR, "app", "config", "slots.json")

# Per-camera polygon exclusion zones (mask areas where detections are ignored).
MASKS_CONFIG_PATH = os.path.join(BASE_DIR, "app", "config", "masks.json")

# ---------------------------------------------------------------------------
# BLACKLIST MODULE
# ---------------------------------------------------------------------------
BLACKLIST_UPLOADS_DIR = os.path.join(BASE_DIR, "data", "blacklist_photos")

# Max upload size per photo, in bytes (8MB).
BLACKLIST_MAX_UPLOAD_BYTES = 8 * 1024 * 1024

BLACKLIST_ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

# EasyOCR language list for plate reading.
OCR_LANGUAGES = ["en"]

# EasyOCR follows the same tier — plate reading moves to the GPU when there
# is one, so it stops competing with detection for CPU time.
OCR_USE_GPU = _PROFILE["ocr_gpu"]

# ---------------------------------------------------------------------------
# MISPARKING DETECTION
# ---------------------------------------------------------------------------
# How many seconds a vehicle door can be open before triggering an alert.
DOOR_OPEN_ALERT_SECONDS = 5

# How many seconds a bike must be in "fallen" aspect ratio to trigger alert.
BIKE_FALLEN_ALERT_SECONDS = 5

# Minimum overlap ratio (IoU) between a vehicle and a parking slot boundary
# line to trigger a "touching line" misparking alert.
LINE_TOUCH_IOU_THRESHOLD = 0.05

# How often the misparking detection engine runs per camera (times per second).
MISPARKING_CHECK_FPS = 1

# --- Slot occupancy geometry -----------------------------------------------
# All three are fractions of the VEHICLE's own bounding-box area, not the
# slot's -- see the note in detection/slot_manager.py occupancy().
#
# They answer three different questions and must stay ordered
# INVOLVEMENT < OCCUPANCY < DOMINANT, or the middle one stops having any effect.

# "Is this vehicle in this slot at all?" Below this, the overlap is incidental
# (a wing mirror clipping the neighbouring bay) and ignored completely.
# This is the bar for straddle detection: 2+ slots over it, none over DOMINANT.
SLOT_INVOLVEMENT_FRACTION = 0.15

# "Should this slot be shown as taken?" Deliberately stricter than involvement,
# so a car clipping the edge of an empty neighbouring bay does not make that bay
# disappear from the free-slot count.
SLOT_OCCUPANCY_FRACTION = 0.30

# "Is this vehicle definitively parked here?" A slot holding at least this much
# of the vehicle wins outright, even if the vehicle also clips a neighbour --
# this is what stops a slightly crooked but genuinely parked car from being
# reported as straddling.
SLOT_DOMINANT_FRACTION = 0.60

# --- Misparking alert throttle ---------------------------------------------
# Minimum seconds between repeat alerts for the same vehicle and same problem.
# A parked car stays misparked indefinitely, so without this the pipeline would
# fire an alert on every processed frame.
MISPARK_ALERT_COOLDOWN_SECONDS = 5

# On cameras with a focus area but no slots, the focus polygon IS the parking
# zone. A stationary vehicle whose ground footprint is less than this fraction
# inside the zone counts as badly parked. 0.9 tolerates a wheel on the line
# while still catching a vehicle genuinely hanging out of the area.
MISPARK_ZONE_CONTAINMENT = 0.9

# Door-open and fallen-bike alerts repeat far less often -- they are prompts for
# someone to walk over and look, not a live status feed.
GENERAL_ALERT_COOLDOWN_SECONDS = 60

# Read plates on vehicles moving slower than this (pixels of centre movement per
# processed frame). 0 would mean "stationary only", which missed every vehicle
# that drove through the gate without stopping -- and a blacklisted vehicle is
# exactly the kind that does not stop. Set generously because at a few FPS a
# slowly-approaching vehicle still shifts a fair distance between frames; raise
# it if plates start coming back as motion-blurred nonsense.
PLATE_OCR_MAX_SPEED_PX = int(os.environ.get("PLATE_OCR_MAX_SPEED_PX", "60"))

# ---------------------------------------------------------------------------
# NOTIFICATIONS
# ---------------------------------------------------------------------------
# Maximum number of notifications kept in memory for the bell icon dropdown.
MAX_NOTIFICATION_QUEUE = 100

# Snapshot directory for alert snapshots.
ALERT_SNAPSHOTS_DIR = os.path.join(BASE_DIR, "data", "alert_snapshots")

# --- Snapshot retention -----------------------------------------------------
# A misparked vehicle stays misparked, so it re-alerts every
# MISPARK_ALERT_COOLDOWN_SECONDS for as long as it sits there. Writing a fresh
# ~0.8MB JPEG on every repeat filled a 251GB disk in normal operation.
#
# Two defences:
#   1. One snapshot per INCIDENT, reused for repeat alerts about the same
#      vehicle and problem (see alert_engine._incident_snapshot).
#   2. A hard cap on the folder, oldest deleted first.
SNAPSHOT_MAX_TOTAL_BYTES = 2 * 1024 * 1024 * 1024      # 2 GB

# How often the retention sweep runs, in seconds. The sweep lists the folder, so
# it should not run on every alert.
SNAPSHOT_SWEEP_INTERVAL_SECONDS = 300

# An incident is considered over when its vehicle has not re-alerted for this
# long; the next alert then starts a new incident and takes a fresh snapshot.
SNAPSHOT_INCIDENT_TTL_SECONDS = 300

# ---------------------------------------------------------------------------
# AUTH / SESSIONS
# ---------------------------------------------------------------------------
SECRET_KEY_PATH = os.path.join(BASE_DIR, "data", "secret_key.txt")


def _load_or_create_secret_key() -> str:
    os.makedirs(os.path.dirname(SECRET_KEY_PATH), exist_ok=True)
    if os.path.exists(SECRET_KEY_PATH):
        with open(SECRET_KEY_PATH, "r") as f:
            key = f.read().strip()
            if key:
                return key
    key = secrets.token_hex(32)
    with open(SECRET_KEY_PATH, "w") as f:
        f.write(key)
    return key


SECRET_KEY = _load_or_create_secret_key()

# How long a login session stays valid without activity (seconds).
SESSION_LIFETIME_SECONDS = 8 * 60 * 60  # 8 hours

# ---------------------------------------------------------------------------
# SERVER
# ---------------------------------------------------------------------------
HOST = "0.0.0.0"
PORT = 8000
DEBUG = False

# Runs last: the check compares TRACKER_CONFIG against the detection
# thresholds, which are defined further down this file.
_check_tracker_thresholds()
