"""
Entry/exit counting on top of ByteTrack-assigned persistent IDs.

ByteTrack (running inside vehicle_detector.py's model.track() call) already
assigns stable IDs per camera. This file watches each persistent track's
position relative to the camera's configured counting line, and fires an
entry/exit event exactly once per genuine crossing.

Improvements over the original version:
  - Track validation: minimum consecutive detections before counting
  - Track smoothing: exponential moving average of center position to
    reduce jitter-induced false crossings
  - Duplicate prevention: tracks that have already generated an event in
    one direction cannot re-trigger in the same direction
  - Better occlusion handling: increased track buffer (45 frames)
  - Bounding box expansion tracking for door-open detection

LINE ORIENTATION: a camera's counting line can be "horizontal" (crossing
measured along Y -- vehicle moves down=entry/up=exit) or "vertical"
(crossing measured along X -- vehicle moves right=entry/left=exit).
"""
import time
from collections import deque
from app.config import settings


class TrackState:
    """Per-track bookkeeping: which side of the counting line this track
    was last seen on, so we can detect the moment it crosses."""

    def __init__(self, track_id, detection, line_side):
        self.id = track_id
        self.detection = detection

        # Rolling ballot of per-frame classifications. YOLO's raw class for one
        # parked vehicle flickers (car/truck/bus on consecutive frames is normal
        # at distance), and self.vehicle_type used to follow that flicker
        # frame-for-frame -- so the overlay label, the slot's recorded type and
        # any alert text could all disagree between one frame and the next.
        # vehicle_type is now the winner of this ballot, not the latest guess.
        self.type_votes: deque = deque(maxlen=settings.TYPE_VOTE_WINDOW)
        self.type_votes.append(detection.vehicle_type)
        self.vehicle_type = detection.vehicle_type

        self.side = line_side
        self.first_seen = time.time()
        self.last_seen = time.time()
        self.misses = 0
        self.is_pushed = False
        self.hit_count = 1  # consecutive detection count
        self.has_entered = False  # prevent duplicate entry events
        self.has_exited = False   # prevent duplicate exit events

        # Smoothed center position (exponential moving average)
        self.smooth_cx = detection.center[0]
        self.smooth_cy = detection.center[1]

        # Motion history: last N smoothed center positions for trail drawing
        self.motion_history: deque = deque(maxlen=12)
        self.motion_history.append((self.smooth_cx, self.smooth_cy))

        # Velocity vector (pixels/frame) for direction arrow
        self.vx: float = 0.0
        self.vy: float = 0.0

        # Human-readable movement direction label
        self.direction: str = "stationary"

        # Speed in pixels/frame (magnitude of velocity vector)
        self.speed_px: float = 0.0

        # Number plate text detected by OCR (empty string = not yet read)
        self.plate_number: str = ""
        # Timestamp of last plate read so we don't re-display a stale read
        self.plate_read_at: float = 0.0
        # Door-open / fallen-bike tracking: track box width changes
        self.initial_box_width = detection.box[2] - detection.box[0]
        self.initial_box_height = detection.box[3] - detection.box[1]
        self.stationary_since = None  # timestamp when vehicle became stationary
        self.box_expansion_since = None  # timestamp when box width suddenly grew

    def update(self, detection, new_side):
        crossed = None
        if new_side != self.side:
            if new_side == "forward" and not self.has_entered:
                if self.hit_count >= settings.TRACK_MIN_HITS:
                    crossed = "entry"
                    self.has_entered = True
            elif new_side == "back" and not self.has_exited:
                if self.hit_count >= settings.TRACK_MIN_HITS:
                    crossed = "exit"
                    self.has_exited = True

        self.detection = detection
        self.type_votes.append(detection.vehicle_type)
        self.vehicle_type = self._voted_type()
        self.side = new_side
        self.last_seen = time.time()
        self.misses = 0
        self.hit_count += 1

        # Smooth center position — alpha=0.92 snaps the box almost immediately
        # to the vehicle's actual position. In dense bike parks this prevents
        # the smoothed position from drifting toward a neighbouring vehicle.
        alpha = 0.92
        prev_cx, prev_cy = self.smooth_cx, self.smooth_cy
        self.smooth_cx = alpha * detection.center[0] + (1 - alpha) * self.smooth_cx
        self.smooth_cy = alpha * detection.center[1] + (1 - alpha) * self.smooth_cy
        self.motion_history.append((self.smooth_cx, self.smooth_cy))

        # Compute velocity from smoothed positions (EMA on velocity itself)
        raw_vx = self.smooth_cx - prev_cx
        raw_vy = self.smooth_cy - prev_cy
        vel_alpha = 0.7
        self.vx = vel_alpha * raw_vx + (1 - vel_alpha) * self.vx
        self.vy = vel_alpha * raw_vy + (1 - vel_alpha) * self.vy
        self.speed_px = (self.vx ** 2 + self.vy ** 2) ** 0.5

        # Compute human-readable direction (8 compass points)
        MIN_SPEED = 1.5  # pixels/frame threshold to be considered moving
        if self.speed_px < MIN_SPEED:
            self.direction = "stationary"
        else:
            import math
            angle = math.degrees(math.atan2(-self.vy, self.vx))  # -vy because Y is flipped
            if angle < 0:
                angle += 360
            if angle < 22.5 or angle >= 337.5:
                self.direction = "right"
            elif angle < 67.5:
                self.direction = "up-right"
            elif angle < 112.5:
                self.direction = "up"
            elif angle < 157.5:
                self.direction = "up-left"
            elif angle < 202.5:
                self.direction = "left"
            elif angle < 247.5:
                self.direction = "down-left"
            elif angle < 292.5:
                self.direction = "down"
            else:
                self.direction = "down-right"

        # Track box changes for door-open / stationarity detection
        current_w = detection.box[2] - detection.box[0]
        current_h = detection.box[3] - detection.box[1]
        center_movement = abs(detection.center[0] - self.smooth_cx) + abs(detection.center[1] - self.smooth_cy)

        # Stationary threshold: use a tighter 3px for bikes (they sit very
        # close together and any pixel drift looks like movement), 5px for
        # larger vehicles.
        stationary_threshold = 3.0 if self.vehicle_type == "Bike" else 5.0
        if center_movement < stationary_threshold:
            if self.stationary_since is None:
                self.stationary_since = time.time()
        else:
            self.stationary_since = None
            self.box_expansion_since = None

        # Check for sudden box width expansion (door open indicator)
        if self.initial_box_width > 0 and self.stationary_since is not None:
            expansion_ratio = current_w / self.initial_box_width
            if expansion_ratio > 1.25:  # box grew >25% wider
                if self.box_expansion_since is None:
                    self.box_expansion_since = time.time()
            else:
                self.box_expansion_since = None

        return crossed

    def _voted_type(self) -> str:
        """Most frequent classification across the recent window.

        Ties break toward the CURRENT winner, so a type that is merely level on
        votes cannot displace a settled one -- that would reintroduce exactly
        the flicker the ballot exists to remove.
        """
        if not self.type_votes:
            return self.vehicle_type

        tally: dict[str, int] = {}
        for vote in self.type_votes:
            tally[vote] = tally.get(vote, 0) + 1

        best_type, best_count = self.vehicle_type, tally.get(self.vehicle_type, 0)
        for vtype, count in tally.items():
            if count > best_count:
                best_type, best_count = vtype, count
        return best_type

    @property
    def type_confidence(self) -> float:
        """Share of the recent window agreeing with the reported type (0-1).

        A low value means the classifier is genuinely unsure rather than settled
        -- useful when deciding whether a type is worth putting in an alert.
        """
        if not self.type_votes:
            return 0.0
        agreeing = sum(1 for v in self.type_votes if v == self.vehicle_type)
        return agreeing / len(self.type_votes)

    def kalman_predict(self):
        """Returns a Kalman-predicted (cx, cy) for the next frame so the UI
        keeps drawing the box even when the raw detection briefly drops.
        For now this is just the current smooth position (ByteTrack's internal
        Kalman filter is the authoritative predictor; this is a UI convenience)."""
        return (self.smooth_cx, self.smooth_cy)

    @property
    def is_stationary(self):
        """Returns True if the vehicle has been stationary for > 2 seconds."""
        if self.stationary_since is None:
            return False
        return (time.time() - self.stationary_since) > 2.0

    @property
    def door_open_duration(self):
        """Returns how many seconds the box has been expanded (door proxy).
        Only applies to 4-wheelers (Car, Van, SUV, Bus, Truck). Bikes/scooters never have doors."""
        vtype = (getattr(self, "vehicle_type", "") or "").lower()
        if any(b in vtype for b in ["motorcycle", "bike", "bicycle", "scooter", "two-wheeler", "rickshaw", "auto", "person"]):
            return 0.0
        if self.box_expansion_since is None:
            return 0.0
        return time.time() - self.box_expansion_since

    @property
    def is_bike_fallen(self):
        """Heuristic: a standing bike is tall+narrow; a fallen bike is
        wide+short. If the aspect ratio flips significantly from initial,
        the bike may have fallen."""
        if self.vehicle_type != "Bike":
            return False
        if self.detection is None:
            return False
        w = self.detection.box[2] - self.detection.box[0]
        h = self.detection.box[3] - self.detection.box[1]
        initial_aspect = self.initial_box_width / max(self.initial_box_height, 1)
        current_aspect = w / max(h, 1)
        # If the aspect ratio changed dramatically (bike tipped over)
        return (initial_aspect < 0.8 and current_aspect > 1.3) or \
               (initial_aspect > 1.2 and current_aspect < 0.6)


def _line_side(detection, orientation: str, line_pixel: float) -> str:
    """Returns 'forward' or 'back' depending on which side of the line the
    detection's center is on."""
    cx, cy = detection.center
    if orientation == "horizontal":
        return "forward" if cy > line_pixel else "back"
    else:
        return "forward" if cx > line_pixel else "back"


class VehicleTracker:
    """One instance per camera. Consumes already-tracked Detection objects
    (with stable track_id from ByteTrack) and fires entry/exit events on
    line crossings."""

    def __init__(self, cam_id, line_orientation=None, line_position=None):
        self.cam_id = cam_id
        self.line_orientation = line_orientation or settings.DEFAULT_LINE_ORIENTATION
        self.line_position = line_position if line_position is not None else settings.DEFAULT_LINE_POSITION
        self.tracks: dict[int, TrackState] = {}
        self.entry_count = 0
        self.exit_count = 0

    def set_line(self, orientation: str, position: float):
        self.line_orientation = orientation
        self.line_position = position

    def line_pixel(self, frame_width: int, frame_height: int) -> float:
        if self.line_orientation == "horizontal":
            return self.line_position * frame_height
        return self.line_position * frame_width

    def update(self, vehicle_detections, frame_width: int, frame_height: int):
        """
        vehicle_detections: list of Detection objects for this frame (vehicles
        only -- exclude persons before calling this).

        Returns (tracks, events) where events is a list of
        (track_id, "entry"|"exit", vehicle_type) tuples for crossings that
        happened in this update.
        """
        line_px = self.line_pixel(frame_width, frame_height)
        seen_ids = set()
        events = []

        for det in vehicle_detections:
            if det.track_id is None:
                continue
            seen_ids.add(det.track_id)
            side = _line_side(det, self.line_orientation, line_px)

            existing = self.tracks.get(det.track_id)
            if existing is None:
                self.tracks[det.track_id] = TrackState(det.track_id, det, side)
            else:
                crossed = existing.update(det, side)
                if crossed == "entry":
                    self.entry_count += 1
                    events.append((det.track_id, "entry", existing.vehicle_type))
                elif crossed == "exit":
                    self.exit_count += 1
                    events.append((det.track_id, "exit", existing.vehicle_type))

        # Age out tracks ByteTrack itself has dropped
        for track_id, track in list(self.tracks.items()):
            if track_id not in seen_ids:
                track.misses += 1
                if track.misses > settings.TRACK_BUFFER_FRAMES:
                    del self.tracks[track_id]

        return list(self.tracks.values()), events

    def associate_pushers(self, person_detections, overlap_threshold=0.15):
        """Marks any Bike track as `is_pushed = True` if a person
        detection's box is closely adjacent/overlapping it this frame."""
        for track in self.tracks.values():
            if track.vehicle_type != "Bike":
                continue
            vx1, vy1, vx2, vy2 = track.detection.box
            track.is_pushed = False
            for person in person_detections:
                px1, py1, px2, py2 = person.box
                horiz_gap = max(px1 - vx2, vx1 - px2, 0)
                vert_overlap = min(vy2, py2) - max(vy1, py1)
                if horiz_gap < (vx2 - vx1) * 0.5 and vert_overlap > 0:
                    track.is_pushed = True
                    break

    @property
    def vehicles_inside(self):
        return max(self.entry_count - self.exit_count, 0)

    def counts_by_type(self):
        counts = {}
        for t in self.tracks.values():
            counts[t.vehicle_type] = counts.get(t.vehicle_type, 0) + 1
        return counts

    def get_stationary_vehicles(self):
        """Returns list of tracks that are currently stationary (for
        misparking detection purposes)."""
        return [t for t in self.tracks.values() if t.is_stationary]

    def get_door_open_vehicles(self):
        """Returns list of tracks with suspected open doors (box expanded
        while stationary for extended period)."""
        return [t for t in self.tracks.values()
                if t.door_open_duration >= settings.DOOR_OPEN_ALERT_SECONDS]

    def get_fallen_bikes(self):
        """Returns list of bike tracks that appear to have fallen."""
        return [t for t in self.tracks.values() if t.is_bike_fallen]
