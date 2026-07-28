"""
Per-camera processing pipeline.

Each PipelineWorker owns its OWN VehicleDetector instance (one YOLO
model per camera) instead of sharing one model across all cameras —
required because ByteTrack keeps per-stream state INSIDE the model.

New in this version:
  - Polygon exclusion zone filtering (mask_manager) applied after detection
  - Number plate OCR submission for stationary vehicles
  - Adaptive FPS with auto-slowdown under load
  - Alert processing decoupled into thread pool
  - Live FPS readout in overlay
"""
import logging
import threading
import time
import cv2
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from app.config import settings
from app.detection.vehicle_detector import VehicleDetector
from app.detection.mask_manager import mask_manager
from app.tracking.vehicle_tracker import VehicleTracker
from app.detection.slot_manager import slot_manager
from app.detection.line_manager import line_manager
from app.detection.vehicle_classifier import get_vehicle_color
from app.database import db

# Shared thread pools
_alert_executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="alert")
_ocr_executor   = ThreadPoolExecutor(max_workers=2, thread_name_prefix="ocr")

_logger = logging.getLogger("pipeline")


def _submit(executor, fn, *args):
    """Submit to a thread pool and LOG any exception the task raises.

    Executor.submit() parks exceptions inside the returned Future. Nothing here
    ever calls .result(), so before this wrapper a failure anywhere in the alert
    or OCR path vanished without trace -- the overlay kept drawing boxes (it runs
    inline) while no alert was ever recorded, which is indistinguishable from
    "the detection logic didn't fire".
    """
    def _done(fut):
        exc = fut.exception()
        if exc is not None:
            _logger.error("%s failed in background: %s", fn.__name__, exc,
                          exc_info=exc)

    try:
        future = executor.submit(fn, *args)
    except RuntimeError:
        # "cannot schedule new futures after shutdown" -- the pools are closed
        # during app teardown while pipeline threads are still looping. Letting
        # this propagate KILLED the whole pipeline thread ("Exception in thread
        # pipeline-cam_camera_4"), taking detection down with it. Shutdown is
        # not an error worth crashing over; just stop submitting.
        return None
    except Exception:
        _logger.exception("Could not submit %s to its thread pool", fn.__name__)
        return None

    future.add_done_callback(_done)
    return future


class PipelineWorker:
    def __init__(self, cam_id, has_url: bool = True):
        self.cam_id = cam_id
        self.camera_stream = None  # set by PipelineManager

        self._has_url = has_url
        self.detector = VehicleDetector(cam_id) if has_url else None

        line_cfg = line_manager.get_line(cam_id)
        self.tracker = VehicleTracker(cam_id, line_cfg["orientation"], line_cfg["position"])

        self._running = False
        self._thread = None
        self._lock = threading.Lock()

        self._last_tracks = []
        self._last_slot_status = []
        self._last_assignments = {}
        self._last_inference_time = 0.0
        self._latency_ms = 0
        self._last_frame = None

        self._frame_times = []
        self._actual_fps = 0.0

        # Plate reader integration (lazy import avoids errors if not installed)
        self._plate_reader_ok: bool | None = None  # None = not yet checked

    def _ensure_detector(self):
        if self.detector is None:
            self.detector = VehicleDetector(self.cam_id)

    def _check_plate_reader(self) -> bool:
        if self._plate_reader_ok is None:
            try:
                from app.detection.plate_reader import is_available
                self._plate_reader_ok = is_available()
            except Exception:
                self._plate_reader_ok = False
        return self._plate_reader_ok

    def start(self):
        self._running = True
        self._thread = threading.Thread(
            target=self._run, daemon=True, name=f"pipeline-{self.cam_id}"
        )
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=3)

    def refresh_line_config(self):
        line_cfg = line_manager.get_line(self.cam_id)
        self.tracker.set_line(line_cfg["orientation"], line_cfg["position"])

    def _run(self):
        min_interval = 1.0 / settings.DETECTION_FPS

        try:
            from app.alerts.alert_engine import process_frame_alerts
            has_alert_engine = True
        except ImportError:
            has_alert_engine = False

        try:
            from app.detection.plate_reader import read_plate_async
            has_plate_reader = True
        except ImportError:
            has_plate_reader = False

        while self._running:
            if self.camera_stream is None:
                time.sleep(0.05)
                continue

            frame, age = self.camera_stream.get_latest_frame(copy=False)
            if frame is None:
                time.sleep(0.05)
                continue

            # Adaptive FPS — skip sleep if we're behind
            now = time.time()
            elapsed = now - self._last_inference_time
            if elapsed < min_interval:
                remaining = min_interval - elapsed
                if remaining > 0.005:
                    time.sleep(remaining)
            self._last_inference_time = time.time()

            # --- FOCUS AREA ---
            # Mask first (so anything inside the crop rectangle but outside the
            # drawn polygon is still excluded), then CROP to the polygon's
            # bounding box so the detector never sees the rest of the frame.
            #
            # Masking alone left the excluded region costing full inference time
            # as black pixels. Cropping removes that work entirely, and gives
            # the remaining area more of the model's fixed input resolution --
            # which is what makes small bikes in a dense lot detectable.
            #
            # With no focus area drawn, focus_roi() returns None and the whole
            # frame is processed exactly as before.
            infer_frame = mask_manager.apply_focus_mask(self.cam_id, frame)

            h_f, w_f = frame.shape[:2]
            roi = mask_manager.focus_roi(self.cam_id, w_f, h_f)
            if roi is not None:
                rx1, ry1, rx2, ry2 = roi
                infer_frame = infer_frame[ry1:ry2, rx1:rx2]

            self._ensure_detector()
            self.detector.roi_cropped = roi is not None
            t0 = time.time()
            all_detections = self.detector.detect_and_track(infer_frame)
            inference_ms = (time.time() - t0) * 1000

            # Detections came back in CROP coordinates; every consumer (slots,
            # lines, overlays, snapshots) works in full-frame coordinates, so
            # shift them back before anything else touches them.
            if roi is not None:
                rx1, ry1, _rx2, _ry2 = roi
                for det in all_detections:
                    bx1, by1, bx2, by2 = det.box
                    det.box = (bx1 + rx1, by1 + ry1, bx2 + rx1, by2 + ry1)
                    cx, cy = det.center
                    det.center = (cx + rx1, cy + ry1)


            # Adaptive FPS bookkeeping
            self._frame_times.append(inference_ms)
            if len(self._frame_times) > 10:
                self._frame_times.pop(0)
            avg_ms = sum(self._frame_times) / len(self._frame_times)
            if avg_ms > min_interval * 1000 * 1.5:
                min_interval = min(1.0 / 15, avg_ms / 1000 * 1.1)
            else:
                min_interval = 1.0 / settings.DETECTION_FPS
            self._actual_fps = 1000.0 / max(avg_ms, 1)

            # Persons are tracked only to spot a pushed scooter; they must not
            # be counted across the line or judged against parking slots.
            vehicle_dets = [d for d in all_detections if not d.is_person]
            person_dets  = [d for d in all_detections if d.is_person]

            tracks, events = self.tracker.update(vehicle_dets, w_f, h_f)
            self.tracker.associate_pushers(person_dets)
            slot_status, assignments = slot_manager.occupancy(
                self.cam_id, vehicle_dets, w_f, h_f)

            for track_id, event_type, vehicle_type in events:
                db.log_vehicle_event(self.cam_id, track_id, event_type, vehicle_type)

            with self._lock:
                self._last_tracks = tracks
                self._last_slot_status = slot_status
                self._last_assignments = assignments
                self._latency_ms = round(inference_ms, 1)
                self._last_frame = frame

            # --- PLATE OCR (async) ---
            # Read plates on stationary AND slow-moving vehicles, not stationary
            # only. A blacklisted vehicle usually never STOPS -- it drives
            # through the gate -- so a stationary-only gate meant its plate was
            # never read and the blacklist alert never fired. A vehicle entering
            # a gate is decelerating, so its crop is still sharp below
            # PLATE_OCR_MAX_SPEED_PX; above that the motion blur makes OCR
            # guesswork and it is skipped.
            if has_plate_reader:
                for track in tracks:
                    if track.vehicle_type == "Person":
                        continue
                    if track.plate_number:  # already confirmed
                        continue
                    if getattr(track, "speed_px", 0.0) > settings.PLATE_OCR_MAX_SPEED_PX:
                        continue
                    _frame_ref = frame  # local ref for closure
                    _track_ref = track

                    def _plate_cb(tid, plate, _t=_track_ref):
                        if plate:
                            _t.plate_number = plate
                            _t.plate_read_at = time.time()

                    _submit(_ocr_executor, read_plate_async,
                            track.id, _frame_ref, track.detection.box, _plate_cb)

            # --- ALERT PROCESSING (non-blocking thread pool) ---
            if has_alert_engine:
                _cam_id     = self.cam_id
                _tracks_snap = list(tracks)
                _slots_snap  = list(slot_status)
                _assign_snap = dict(assignments)
                _frame_copy  = frame.copy()
                _submit(_alert_executor, process_frame_alerts,
                        _cam_id, _tracks_snap, _slots_snap, _assign_snap, _frame_copy)

    # ------------------------------------------------------------------ #
    # OVERLAY DATA                                                         #
    # ------------------------------------------------------------------ #
    def get_overlay_data(self):
        with self._lock:
            return {
                "tracks":           list(self._last_tracks),
                "slot_status":      list(self._last_slot_status),
                "assignments":      dict(self._last_assignments),
                "entry_count":      self.tracker.entry_count,
                "exit_count":       self.tracker.exit_count,
                "vehicles_inside":  self.tracker.vehicles_inside,
                "inference_ms":     self._latency_ms,
                "actual_fps":       round(self._actual_fps, 1),
                "line_orientation": self.tracker.line_orientation,
                "line_position":    self.tracker.line_position,
            }

    # ------------------------------------------------------------------ #
    # OVERLAY AS JSON (WebRTC path)                                        #
    # ------------------------------------------------------------------ #
    def get_overlay_json(self) -> dict:
        """Overlay geometry for client-side canvas rendering.

        All coordinates are NORMALIZED to 0-1 against the source frame, so the
        browser can scale them to whatever size the <video> element happens to
        be without knowing the camera's resolution. This is the payload that
        replaces the server-side JPEG burn-in: a few hundred bytes of geometry
        instead of a re-encoded frame per client.
        """
        with self._lock:
            frame = self._last_frame
            tracks = list(self._last_tracks)
            slots = list(self._last_slot_status)
            assignments = dict(self._last_assignments)
            latency = self._latency_ms
            fps = self._actual_fps

        if frame is None:
            h, w = 1, 1
        else:
            h, w = frame.shape[:2]

        has_slots = bool(slots)
        out_tracks = []
        for t in tracks:
            if t.detection is None:
                continue
            x1, y1, x2, y2 = t.detection.box

            flag = ""
            if has_slots and t.vehicle_type != "Person" and t.is_stationary:
                a = assignments.get(t.id)
                if a is None:
                    flag = "MISPARKED"
                elif a["status"] == "straddling":
                    flag = "STRADDLING " + "/".join(str(s) for s in a["slot_ids"])

            out_tracks.append({
                "id": t.id,
                "type": t.vehicle_type,
                "box": [x1 / w, y1 / h, x2 / w, y2 / h],
                "color": "#%02x%02x%02x" % tuple(reversed(get_vehicle_color(t.vehicle_type))),
                "plate": getattr(t, "plate_number", "") or "",
                "flag": flag,
                "pushed": bool(getattr(t, "is_pushed", False)),
                "door_open": getattr(t, "door_open_duration", 0) > 2,
            })

        return {
            "w": w, "h": h,
            "tracks": out_tracks,
            "slots": [{
                "id": s["id"],
                "points": s["points"],          # already normalized on disk
                "occupied": s["occupied"],
                "type": s["vehicle_type"],
            } for s in slots],
            "masks": [m["points"] for m in mask_manager.get_masks(self.cam_id)],
            "line": {
                "orientation": self.tracker.line_orientation,
                "position": self.tracker.line_position,
            },
            "stats": {
                "entry": self.tracker.entry_count,
                "exit": self.tracker.exit_count,
                "inside": self.tracker.vehicles_inside,
                "inference_ms": latency,
                "fps": round(fps, 1),
            },
        }

    # ------------------------------------------------------------------ #
    # DRAW OVERLAY                                                         #
    # ------------------------------------------------------------------ #
    def draw_overlay(self, frame, max_width: int = None):
        """Draws bounding boxes, trails, masks, slots, and counting line.

        RESIZE-THEN-DRAW. The caller used to draw on the full-resolution frame
        and THEN shrink it to the stream width -- which ran every 1px box
        through cv2.resize's interpolation and smeared each line across two
        rows. That is what made the boxes look broken and faded at 1080p.

        By resizing the bare frame FIRST and drawing at the final display size,
        every line is rendered once, at exactly the width it is shown, so a 1px
        box stays one crisp pixel. Absolute-pixel inputs (slot polygons, track
        boxes, motion trails) are scaled by the same factor; normalised inputs
        (focus zones, counting line) use the post-resize dimensions and need no
        change.
        """
        data = self.get_overlay_data()

        h0, w0 = frame.shape[:2]
        if max_width and w0 > max_width:
            s = max_width / float(w0)
            out = cv2.resize(frame, (max_width, int(round(h0 * s))),
                             interpolation=cv2.INTER_AREA)
        else:
            s = 1.0
            out = frame.copy()
        h, w = out.shape[:2]

        def _sx(v):  # scale an x/width pixel value into display space
            return int(round(v * s))
        _sy = _sx

        # --- Draw Focus Mask Zones (ROI border) ---
        masks = mask_manager.get_masks(self.cam_id)
        for mask in masks:
            pts = np.array(
                [[int(p[0] * w), int(p[1] * h)] for p in mask["points"]],
                dtype=np.int32
            )
            if len(pts) >= 3:
                # Thin border for the active Focus Area (all overlay lines are
                # kept 1px per the "thin, unbroken boxes" requirement).
                cv2.polylines(out, [pts], True, (0, 255, 0), 1, cv2.LINE_AA)
                label_pt = (pts[0][0], max(pts[0][1] - 5, 10))
                cv2.putText(out, f"FOCUS AREA", label_pt,
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)

        # --- Slots ---
        for slot in data["slot_status"]:
            pts = [(_sx(x), _sy(y)) for x, y in slot["points_px"]]
            if len(pts) < 3:
                continue
            color = (0, 0, 255) if slot["occupied"] else (0, 200, 0)
            cv2.polylines(out, [np.array(pts)], True, color, 1, cv2.LINE_AA)
            label = f"{slot['id']}: {'OCCUPIED' if slot['occupied'] else 'FREE'}"
            cv2.putText(out, label, pts[0], cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

        # --- Tracks ---
        assignments = data["assignments"]
        has_slots = bool(data["slot_status"])
        for track in data["tracks"]:
            bx1, by1, bx2, by2 = track.detection.box
            x1, y1, x2, y2 = _sx(bx1), _sy(by1), _sx(bx2), _sy(by2)
            color  = get_vehicle_color(track.vehicle_type)
            speed  = getattr(track, "speed_px", 0.0)
            direction = getattr(track, "direction", "stationary")

            # Flag parking problems on the live view with the same verdict the
            # alert engine uses, so the overlay and the alert never disagree.
            parking_flag = ""
            if has_slots and track.vehicle_type != "Person" and track.is_stationary:
                assign = assignments.get(track.id)
                if assign is None:
                    parking_flag = "MISPARKED"
                elif assign["status"] == "straddling":
                    parking_flag = "STRADDLING " + "/".join(str(s) for s in assign["slot_ids"])
            if parking_flag:
                color = (0, 0, 255)  # red overrides the per-type colour

            # Motion trail line
            history = list(getattr(track, "motion_history", []))
            if len(history) >= 2 and speed > 1.5:
                for i in range(1, len(history)):
                    alpha_frac = i / max(len(history) - 1, 1)
                    thickness  = max(1, int(3 * alpha_frac))
                    trail_color = tuple(int(c * alpha_frac) for c in color)
                    pt1 = (_sx(history[i - 1][0]), _sy(history[i - 1][1]))
                    pt2 = (_sx(history[i][0]),     _sy(history[i][1]))
                    cv2.line(out, pt1, pt2, trail_color, thickness)

            # Bounding box
            # Thin 1px box (server-side overlay / MJPEG fallback path). Kept in
            # step with the WebRTC canvas so both render the same weight.
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)

            # Label parts
            label_parts = [f"ID {track.id}", track.vehicle_type]
            if direction != "stationary" and speed > 1.5:
                label_parts.append(f"[{direction}]")
            if getattr(track, "is_pushed", False):
                label_parts.append("(pushed)")
            if getattr(track, "door_open_duration", 0) > 2:
                label_parts.append("[DOOR OPEN]")
            if parking_flag:
                label_parts.append(f"[{parking_flag}]")

            label = " ".join(label_parts)
            (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(out, (x1, max(y1 - lh - 10, 0)),
                          (x1 + lw + 4, max(y1 - 2, lh)), (0, 0, 0), -1)
            cv2.putText(out, label, (x1 + 2, max(y1 - 5, lh + 2)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

            # Plate number (shown below bounding box in cyan)
            plate = getattr(track, "plate_number", "")
            if plate:
                plate_label = f"PLATE: {plate}"
                (pw, ph), _ = cv2.getTextSize(plate_label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
                cv2.rectangle(out, (x1, y2 + 2), (x1 + pw + 4, y2 + ph + 8), (0, 0, 0), -1)
                cv2.putText(out, plate_label, (x1 + 2, y2 + ph + 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)

        # --- Counting line ---
        if data["line_orientation"] == "horizontal":
            line_y = int(data["line_position"] * h)
            cv2.line(out, (0, line_y), (w, line_y), (255, 255, 0), 1, cv2.LINE_AA)
        else:
            line_x = int(data["line_position"] * w)
            cv2.line(out, (line_x, 0), (line_x, h), (255, 255, 0), 1, cv2.LINE_AA)

        # --- Stats header ---
        stats_text = (
            f"In: {data['entry_count']}  Out: {data['exit_count']}  "
            f"Inside: {data['vehicles_inside']}  "
            f"Infer: {data['inference_ms']}ms  FPS: {data['actual_fps']}"
        )
        cv2.rectangle(out, (0, 0), (out.shape[1], 28), (0, 0, 0), -1)
        cv2.putText(out, stats_text, (8, 19),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

        return out


# ======================================================================
# Pipeline Manager
# ======================================================================
class PipelineManager:
    def __init__(self, camera_manager):
        self.camera_manager = camera_manager
        self.workers: dict[str, PipelineWorker] = {}
        self._lock = threading.Lock()
        for cam_id, stream in camera_manager.streams.items():
            worker = PipelineWorker(cam_id, has_url=bool(stream.url))
            worker.camera_stream = stream
            self.workers[cam_id] = worker

    def start_all(self):
        for w in self.workers.values():
            w.start()

    def stop_all(self):
        for w in self.workers.values():
            w.stop()

    def get(self, cam_id) -> PipelineWorker | None:
        return self.workers.get(cam_id)

    def add_camera(self, cam_id: str, camera_stream) -> PipelineWorker:
        worker = PipelineWorker(cam_id, has_url=True)
        worker.camera_stream = camera_stream
        with self._lock:
            self.workers[cam_id] = worker
        worker.start()
        return worker

    def remove_camera(self, cam_id: str) -> bool:
        with self._lock:
            worker = self.workers.pop(cam_id, None)
        if worker is None:
            return False
        worker.stop()
        return True
