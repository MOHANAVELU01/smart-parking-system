"""
Alert Engine.

Processes tracked vehicles against parking slots and the blacklist database to
generate misparking, straddling, door-open and fallen-bike alerts.

Misparking logic:
  slot_manager.occupancy() returns an `assignments` map keyed by track_id, so
  each vehicle is judged on its OWN slot coverage. An earlier version compared
  vehicle TYPES across all slots ("is any slot occupied by a Car?"), which meant
  a single correctly parked car masked every misparked car in the frame.

  A vehicle is reported when it is stationary and either:
    - "outside"    -- not meaningfully inside any drawn slot, or
    - "straddling" -- meaningfully inside two or more slots, dominating none.

Throttling:
  Misparking repeats at MISPARK_ALERT_COOLDOWN_SECONDS (5s) because a parked car
  stays misparked forever and would otherwise alert on every processed frame.
  Door-open / fallen-bike use the slower GENERAL_ALERT_COOLDOWN_SECONDS.

Snapshots:
  Every alert saves a frame with the offending vehicle's bounding box drawn and
  labelled, so the recipient can tell which vehicle is meant without having to
  match coordinates by eye.
"""
import time
import threading
from datetime import datetime

import cv2
import os
import logging

from app.database import db
from app.config import settings
from app.detection.mask_manager import mask_manager
from app.detection.vehicle_classifier import get_vehicle_color
from app.notifications.notification_service import notification_service

logger = logging.getLogger("alerts")

# Track which alerts we've recently fired to avoid spamming.
# Mutated from the pipeline's alert thread pool (4 workers), so it needs a lock.
# key -> (last_fired_ts, repeat_count). The repeat count drives the backoff in
# _should_fire_alert so an unchanging incident stops spamming.
_recent_alerts: dict[str, tuple[float, int]] = {}
_recent_lock = threading.Lock()

# Repeats back off 5s -> 10s -> 20s ... up to this ceiling.
_MAX_ALERT_INTERVAL = 300.0
# No alert for this long means the incident ended; the next one starts fresh.
_INCIDENT_RESET_SECONDS = 600.0

# key -> (snapshot_filename, last_seen_ts). Lets repeat alerts about the same
# ongoing incident reuse one image instead of writing a new one each time.
_incident_snapshots: dict[str, tuple[str, float]] = {}
_last_sweep = 0.0


def _should_fire_alert(cam_id: str, track_id: int, alert_key: str,
                       cooldown: float) -> bool:
    key = f"{cam_id}_{track_id}_{alert_key}"
    now = time.time()
    with _recent_lock:
        last_fired, repeats = _recent_alerts.get(key, (0.0, 0))

        # A vehicle parked wrong stays parked wrong, so a flat cooldown re-fires
        # the SAME alert forever: the log showed track 2 straddling S6/S8/S9 and
        # tracks 3/46/249 outside, each re-alerting every 5 seconds without end
        # -- thousands of rows an hour, all describing one unchanged situation.
        #
        # The first report is still immediate; repeats then back off, so an
        # ongoing incident is a periodic reminder instead of a flood. A gap
        # longer than the reset window means the vehicle left and came back,
        # which is genuinely new and starts over at full urgency.
        if last_fired and now - last_fired > _INCIDENT_RESET_SECONDS:
            repeats = 0

        required = min(cooldown * (2 ** repeats), _MAX_ALERT_INTERVAL)
        if last_fired and now - last_fired <= required:
            return False

        _recent_alerts[key] = (now, repeats + 1)

        # Tracks are transient; without pruning this dict grows for the life of
        # the process. Anything older than an hour can never suppress again.
        if len(_recent_alerts) > 2000:
            cutoff = now - 3600
            for k in [k for k, (t, _r) in _recent_alerts.items() if t < cutoff]:
                del _recent_alerts[k]
    return True


def sweep_snapshots(force: bool = False) -> int:
    """Delete oldest snapshots until the folder is under its size cap.

    Without this the folder grows without bound: a stationary misparked vehicle
    re-alerts every few seconds for as long as it is parked. Returns the number
    of files removed.
    """
    global _last_sweep
    now = time.time()
    with _recent_lock:
        if not force and now - _last_sweep < settings.SNAPSHOT_SWEEP_INTERVAL_SECONDS:
            return 0
        _last_sweep = now

    d = settings.ALERT_SNAPSHOTS_DIR
    if not os.path.isdir(d):
        return 0

    try:
        entries = []
        total = 0
        for name in os.listdir(d):
            path = os.path.join(d, name)
            try:
                st = os.stat(path)
            except OSError:
                continue
            entries.append((st.st_mtime, st.st_size, path))
            total += st.st_size

        if total <= settings.SNAPSHOT_MAX_TOTAL_BYTES:
            return 0

        entries.sort()          # oldest first
        removed = 0
        for _mtime, size, path in entries:
            if total <= settings.SNAPSHOT_MAX_TOTAL_BYTES:
                break
            try:
                os.remove(path)
                total -= size
                removed += 1
            except OSError:
                continue

        if removed:
            logger.info("Snapshot retention: removed %d old snapshots (folder now %.0f MB)",
                        removed, total / 1024 / 1024)
        return removed
    except Exception:
        logger.exception("Snapshot retention sweep failed")
        return 0


def _incident_snapshot(cam_id: str, track_id: int, alert_key: str, frame,
                       track, caption: str) -> str:
    """Snapshot filename for this alert, reusing the incident's existing one.

    The 5-second cooldown governs how often the OPERATOR is told, not how often
    we write to disk. A vehicle parked wrong for an hour is one incident and
    needs one image, not 720 of them.
    """
    key = f"{cam_id}_{track_id}_{alert_key}"
    now = time.time()

    with _recent_lock:
        existing = _incident_snapshots.get(key)
        if existing and now - existing[1] < settings.SNAPSHOT_INCIDENT_TTL_SECONDS:
            # Refresh the incident's clock so it stays alive while re-alerting.
            _incident_snapshots[key] = (existing[0], now)
            return existing[0]

    filename = _save_snapshot(cam_id, track_id, frame, track, caption)

    with _recent_lock:
        if filename:
            _incident_snapshots[key] = (filename, now)
        # Expire incidents that have gone quiet, so this dict cannot grow
        # unbounded across a long run.
        if len(_incident_snapshots) > 500:
            stale = [k for k, (_f, t) in _incident_snapshots.items()
                     if now - t > settings.SNAPSHOT_INCIDENT_TTL_SECONDS]
            for k in stale:
                del _incident_snapshots[k]

    sweep_snapshots()
    return filename


def _save_snapshot(cam_id: str, track_id: int, frame, track=None,
                   caption: str = "") -> str:
    """Save an alert snapshot with the offending vehicle boxed and labelled.

    Returns the bare filename (served by /media/snapshots/<name>), or "" if the
    write failed -- callers treat an empty filename as "no snapshot".
    """
    try:
        os.makedirs(settings.ALERT_SNAPSHOTS_DIR, exist_ok=True)

        annotated = frame.copy()
        if track is not None and getattr(track, "detection", None) is not None:
            x1, y1, x2, y2 = map(int, track.detection.box)
            colour = get_vehicle_color(getattr(track, "vehicle_type", ""))

            # Heavy box + a contrasting outer edge, so it reads against both a
            # bright tarmac background and a dark one.
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 255, 255), 5)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), colour, 3)

            label = caption or f"{getattr(track, 'vehicle_type', 'Vehicle')} ID {track_id}"
            (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)

            # Prefer the label above the box; drop it inside if there's no room.
            ty = y1 - 8
            if ty - lh < 0:
                ty = y2 + lh + 12
            cv2.rectangle(annotated, (x1, ty - lh - 6), (x1 + lw + 10, ty + 4),
                          (0, 0, 0), -1)
            cv2.putText(annotated, label, (x1 + 5, ty),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2)

        # Burn the wall-clock time into the image itself -- a snapshot that gets
        # forwarded or downloaded loses the surrounding row's timestamp.
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cv2.putText(annotated, f"{cam_id}  {stamp}", (10, annotated.shape[0] - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4)
        cv2.putText(annotated, f"{cam_id}  {stamp}", (10, annotated.shape[0] - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

        filename = f"{cam_id}_{track_id}_{int(time.time())}.jpg"
        filepath = os.path.join(settings.ALERT_SNAPSHOTS_DIR, filename)
        if not cv2.imwrite(filepath, annotated):
            logger.warning("Snapshot write failed: %s", filepath)
            return ""
        return filename
    except Exception:
        logger.exception("Could not save snapshot for cam=%s track=%s", cam_id, track_id)
        return ""


def process_frame_alerts(cam_id: str, tracks: list, slot_status: list,
                         assignments: dict, frame):
    """Called from pipeline.py every frame to evaluate alert conditions."""

    for track in tracks:
        # People are tracked for the "pushed scooter" association, but they are
        # not vehicles and must never raise a parking violation.
        if getattr(track, "vehicle_type", "") == "Person":
            continue

        # 1. Door Open Detection (ONLY for 4-wheelers like Car, Van, SUV, Bus, Truck -- NOT bikes/scooters)
        vtype = (getattr(track, "vehicle_type", "") or "").lower()
        is_two_wheeler = any(b in vtype for b in ["motorcycle", "bike", "bicycle", "scooter", "two-wheeler", "rickshaw", "auto", "person"])
        door_dur = getattr(track, "door_open_duration", 0)
        if door_dur >= settings.DOOR_OPEN_ALERT_SECONDS and not is_two_wheeler:
            if _should_fire_alert(cam_id, track.id, "door_open",
                                  settings.GENERAL_ALERT_COOLDOWN_SECONDS):
                _fire_door_open(cam_id, track, int(door_dur), frame)

        # 2. Bike Fallen Detection
        if getattr(track, "is_bike_fallen", False) and track.is_stationary:
            if _should_fire_alert(cam_id, track.id, "bike_fallen",
                                  settings.GENERAL_ALERT_COOLDOWN_SECONDS):
                _fire_bike_fallen(cam_id, track, frame)

        # 3. Blacklisted vehicle present
        plate = (getattr(track, "plate_number", "") or "").strip()
        if plate:
            _check_blacklist(cam_id, track, plate, frame)

        # 4. Misparking / straddling (only once the vehicle has settled)
        if track.is_stationary:
            _check_misparking(cam_id, track, slot_status, assignments, frame)


def _check_blacklist(cam_id: str, track, plate: str, frame):
    """Raise an alert when a tracked vehicle's OCR'd plate is blacklisted.

    Nothing previously connected plate OCR to the blacklist table, so the
    Blacklist Alerts page (which queries alert_type='blacklist') could never
    show anything -- no code path in the project created that alert type.
    """
    try:
        entry = db.is_blacklisted(plate)
    except Exception:
        logger.exception("Blacklist lookup failed for plate %s", plate)
        return
    if not entry:
        return

    if not _should_fire_alert(cam_id, track.id, "blacklist",
                              settings.GENERAL_ALERT_COOLDOWN_SECONDS):
        return

    now = datetime.now()
    when = f"{now.strftime('%H:%M:%S')} on {now.strftime('%d-%m-%Y')}"
    driver = entry.get("driver_name") or "Unknown"

    snap = _incident_snapshot(
        cam_id, track.id, "blacklist", frame, track,
        f"BLACKLISTED {plate} - {track.vehicle_type} ID {track.id}")

    msg = (f"Blacklisted vehicle {plate} ({track.vehicle_type}, driver: {driver}) "
           f"detected on camera '{cam_id}' at {when}.")

    db.add_alert("blacklist", msg, cam_id, vehicle_number=plate,
                 vehicle_type=track.vehicle_type, severity="critical",
                 snapshot_filename=snap)
    notification_service.add_notification(
        "blacklist",
        f"BLACKLISTED {plate} seen on '{cam_id}' — {track.vehicle_type}, {driver}.",
        f"/camera/{cam_id}")
    logger.warning("Blacklist alert: cam=%s plate=%s track=%s", cam_id, plate, track.id)


def _fire_door_open(cam_id: str, track, duration_s: int, frame):
    snap = _incident_snapshot(cam_id, track.id, "door_open", frame, track,
                              f"DOOR OPEN {duration_s}s - {track.vehicle_type} ID {track.id}")
    msg = (
        f"Car door left open for {duration_s}s — "
        f"{track.vehicle_type} (ID {track.id}) at camera '{cam_id}'. "
        f"Please check the vehicle immediately."
    )
    db.add_misparking_log(cam_id, "door_open", vehicle_type=track.vehicle_type,
                          snapshot_filename=snap)
    db.add_alert("door_open", msg, cam_id, vehicle_type=track.vehicle_type,
                 snapshot_filename=snap)
    notification_service.add_notification(
        "door_open",
        f"Car door open for {duration_s}s on '{cam_id}' — "
        f"{track.vehicle_type} ID {track.id}. Click VIEW to open camera.",
        f"/camera/{cam_id}",
    )
    logger.warning("Door open alert fired: cam=%s track=%s dur=%ds",
                   cam_id, track.id, duration_s)


def _fire_bike_fallen(cam_id: str, track, frame):
    snap = _incident_snapshot(cam_id, track.id, "bike_fallen", frame, track,
                              f"FALLEN BIKE - ID {track.id}")
    msg = f"Bike (ID {track.id}) appears to have fallen at camera '{cam_id}'."
    db.add_alert("irregular_parking", msg, cam_id, vehicle_type="Bike",
                 snapshot_filename=snap)
    db.add_misparking_log(cam_id, "bike_fallen", vehicle_type="Bike",
                          snapshot_filename=snap)
    notification_service.add_notification(
        "bike_fallen", f"Fallen bike detected on '{cam_id}'.", f"/camera/{cam_id}")


def _check_zone_parking(cam_id: str, track, frame):
    """Misparking check for cameras with a focus area but no slots.

    The focus polygon is treated as the permitted parking zone: a stationary
    vehicle whose footprint hangs out of it is parked badly. Does nothing when
    no focus area is drawn, since then nothing defines "properly parked".
    """
    if frame is None:
        return
    h, w = frame.shape[:2]
    box = track.detection.box

    inside = mask_manager.containment_fraction(cam_id, box, w, h)
    if inside >= settings.MISPARK_ZONE_CONTAINMENT:
        return          # sufficiently inside the zone (or no zone defined)

    if not _should_fire_alert(cam_id, track.id, "outside_zone",
                              settings.MISPARK_ALERT_COOLDOWN_SECONDS):
        return

    now = datetime.now()
    date_str, time_str = now.strftime("%d-%m-%Y"), now.strftime("%H:%M:%S")
    pct = int(round(inside * 100))

    caption = f"OUTSIDE PARKING ZONE - {track.vehicle_type} ID {track.id}"
    msg = (f"{track.vehicle_type} (ID {track.id}) is parked outside the marked "
           f"parking area on camera '{cam_id}' — only {pct}% of the vehicle is "
           f"inside the zone. Detected at {time_str} on {date_str}.")
    bell = (f"Misparked {track.vehicle_type} on '{cam_id}' — outside the parking "
            f"zone ({pct}% inside), at {time_str}.")

    snap = _incident_snapshot(cam_id, track.id, "outside_zone", frame, track, caption)

    db.add_alert("irregular_parking", msg, cam_id,
                 vehicle_type=track.vehicle_type, snapshot_filename=snap)
    db.add_misparking_log(cam_id, "outside_zone", vehicle_type=track.vehicle_type,
                          snapshot_filename=snap, slot_id=None)
    notification_service.add_notification("irregular_parking", bell,
                                          f"/camera/{cam_id}")
    logger.info("Zone misparking alert: cam=%s track=%s inside=%.2f",
                cam_id, track.id, inside)


def _check_misparking(cam_id: str, track, slot_status: list,
                      assignments: dict, frame):
    """Report a stationary vehicle that is outside every slot, or straddling two."""

    # With no slots drawn, fall back to the focus area as the parking zone.
    # A camera can have a focus area but no slots (the GATE camera has 2 lines
    # and 0 slots), and this guard meant misparking could NEVER fire there --
    # the alert path returned before any check ran.
    #
    # Still returns when neither is configured: without slots or a focus zone
    # nothing defines correct parking, and a gate camera would flag every
    # vehicle that merely stopped in view.
    if not slot_status:
        _check_zone_parking(cam_id, track, frame)
        return

    assignment = assignments.get(track.id)

    if assignment is None:
        status = "outside"
        slot_ids = []
    else:
        status = assignment["status"]
        slot_ids = assignment["slot_ids"]

    if status == "parked":
        return

    alert_key = "straddling" if status == "straddling" else "wrong_parking"
    if not _should_fire_alert(cam_id, track.id, alert_key,
                              settings.MISPARK_ALERT_COOLDOWN_SECONDS):
        return

    now = datetime.now()
    date_str = now.strftime("%d-%m-%Y")
    time_str = now.strftime("%H:%M:%S")

    if status == "straddling":
        slots_txt = " & ".join(str(s) for s in slot_ids)
        caption = f"STRADDLING {slots_txt} - {track.vehicle_type} ID {track.id}"
        msg = (
            f"{track.vehicle_type} (ID {track.id}) is parked across two slots "
            f"({slots_txt}) on camera '{cam_id}' — blocking both. "
            f"Detected at {time_str} on {date_str}."
        )
        bell = (f"Straddled parking on '{cam_id}': {track.vehicle_type} "
                f"across slots {slots_txt} at {time_str}.")
        slot_label = slots_txt
    else:
        caption = f"MISPARKED (no slot) - {track.vehicle_type} ID {track.id}"
        msg = (
            f"{track.vehicle_type} (ID {track.id}) parked outside all designated "
            f"slots on camera '{cam_id}'. Detected at {time_str} on {date_str}."
        )
        bell = (f"Misparked {track.vehicle_type} on '{cam_id}' — outside any slot, "
                f"at {time_str}.")
        slot_label = None

    snap = _incident_snapshot(cam_id, track.id, alert_key, frame, track, caption)

    db.add_alert("irregular_parking", msg, cam_id,
                 vehicle_type=track.vehicle_type, snapshot_filename=snap)
    db.add_misparking_log(cam_id, alert_key, vehicle_type=track.vehicle_type,
                          snapshot_filename=snap, slot_id=slot_label)
    notification_service.add_notification("irregular_parking", bell,
                                          f"/camera/{cam_id}")
    logger.info("Misparking alert: cam=%s track=%s status=%s slots=%s",
                cam_id, track.id, status, slot_ids)
