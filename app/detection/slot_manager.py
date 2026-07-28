"""
Parking slot detection (Module 5).

Admin defines slots as polygons (4 points) per camera via the dashboard UI.
Occupancy is determined by checking whether any current vehicle detection's
center point falls inside a slot's polygon. This is the standard, reliable
approach used in most parking-CV systems (more robust than IoU-with-empty-box
since it doesn't require a "this is what empty looks like" reference image
that breaks when lighting changes).
"""
import json
import os
import threading
import cv2
import numpy as np
from shapely.geometry import Polygon, box, Point
from app.config import settings

_lock = threading.Lock()


def _load_all():
    if not os.path.exists(settings.SLOTS_CONFIG_PATH):
        return {}
    with open(settings.SLOTS_CONFIG_PATH, "r") as f:
        return json.load(f)


def _save_all(data):
    os.makedirs(os.path.dirname(settings.SLOTS_CONFIG_PATH), exist_ok=True)
    with open(settings.SLOTS_CONFIG_PATH, "w") as f:
        json.dump(data, f, indent=2)


class SlotManager:
    """One instance shared across the app. Thread-safe read/write of slots.json."""

    def __init__(self):
        self._data = _load_all()

    def get_slots(self, cam_id: str) -> list[dict]:
        with _lock:
            return self._data.get(cam_id, [])

    def set_slots(self, cam_id: str, slots: list[dict]):
        """slots = [{"id": "A1", "points": [[x,y],[x,y],[x,y],[x,y]]}, ...]"""
        with _lock:
            self._data[cam_id] = slots
            _save_all(self._data)

    def add_slot(self, cam_id: str, points: list[list[float]]):
        """points must be NORMALIZED (0-1) fractions of frame width/height,
        e.g. [[0.1, 0.2], [0.3, 0.2], [0.3, 0.5], [0.1, 0.5]] — this keeps the
        slot valid even if camera resolution changes between sessions."""
        with _lock:
            slots = self._data.setdefault(cam_id, [])
            next_num = len(slots) + 1
            slot_id = f"S{next_num}"
            slots.append({"id": slot_id, "points": points})
            _save_all(self._data)
            return slot_id

    def clear_slots(self, cam_id: str):
        with _lock:
            self._data[cam_id] = []
            _save_all(self._data)

    def occupancy(self, cam_id: str, detections, frame_width: int, frame_height: int):
        """
        Returns (slot_status, assignments) for a camera given current detections.

        The old version recorded only a vehicle TYPE per slot, with no link back
        to the detection that filled it. That made it impossible to answer "is
        THIS vehicle parked correctly?" -- the alert engine could only ask "is
        any slot occupied by something of this type?", so one properly parked car
        made every misparked car in frame look compliant. Both return values here
        are keyed by track_id so that question is now answerable.

        slot_status: one dict per slot -- id, points, points_px, occupied,
            vehicle_type, track_id (the dominant occupant), and track_ids (every
            vehicle overlapping it).

        assignments: {track_id: {"status", "slot_id", "slot_ids", "coverage"}}
            status is one of:
              "parked"     -- sits squarely in one slot
              "straddling" -- meaningfully overlaps 2+ slots, dominating none
              "outside"    -- not meaningfully inside any slot

        Overlap is measured as a fraction of the VEHICLE's own box area, not the
        slot's. A slot smaller than the vehicle box (wide-angle cameras, distant
        rows) would otherwise read as fully covered by any vehicle that merely
        clipped its corner.

        Slot points are stored as NORMALIZED (0-1) fractions of the frame so they
        remain valid regardless of camera resolution.
        """
        slots = self.get_slots(cam_id)

        # Build slot polygons once, rather than per detection.
        slot_polys = []
        for slot in slots:
            points_px = [[px * frame_width, py * frame_height] for px, py in slot["points"]]
            try:
                poly = Polygon(points_px)
                if not poly.is_valid or poly.area < 1:
                    continue
            except Exception:
                continue
            slot_polys.append((slot, points_px, poly))

        # coverage[track_id][slot_id] = fraction of the vehicle box inside that slot
        coverage: dict = {}
        # occupants[slot_id] = list of (coverage_fraction, detection)
        occupants: dict = {s["id"]: [] for s, _, _ in slot_polys}

        for det in detections:
            if getattr(det, "is_person", False):
                continue
            track_id = getattr(det, "track_id", None)
            if track_id is None:
                continue

            x1, y1, x2, y2 = det.box
            try:
                det_box = box(x1, y1, x2, y2)
                det_area = det_box.area
            except Exception:
                continue
            if det_area < 1:
                continue

            for slot, points_px, slot_poly in slot_polys:
                frac = 0.0
                try:
                    inter = slot_poly.intersection(det_box).area

                    # Two ways a vehicle can "fill" a slot, and BOTH must count:
                    #
                    #   frac_vehicle -- how much of the vehicle sits in the slot.
                    #     Right when the slot is larger than the vehicle.
                    #   frac_slot    -- how much of the slot the vehicle covers.
                    #     Right when the slot is SMALLER than the vehicle's box.
                    #
                    # Only frac_vehicle was used before, so a bike parked in a
                    # tightly-drawn slot reported the slot as FREE: an
                    # axis-aligned bike box (handlebars, mirrors, angled stance)
                    # is easily 3-4x the slot's area, giving 100/400 = 0.25 --
                    # under the 0.30 occupancy bar even though the bike is
                    # entirely inside the slot.
                    frac_vehicle = inter / det_area
                    frac_slot = inter / slot_poly.area if slot_poly.area > 0 else 0.0
                    frac = max(frac_vehicle, frac_slot)
                except Exception:
                    # Shapely can raise on self-touching polygons; fall back to
                    # the centre-point test, which is coarse but never throws.
                    poly_np = np.array(points_px, dtype=np.float32)
                    cx, cy = det.center
                    if cv2.pointPolygonTest(poly_np, (float(cx), float(cy)), False) >= 0:
                        frac = 1.0

                # Involvement is the looser bar and feeds the parked/straddling
                # verdict; occupancy is stricter and decides whether the slot
                # shows as taken. A car clipping an otherwise-empty neighbour
                # should be judged against both slots without making the empty
                # one vanish from the free count.
                if frac >= settings.SLOT_INVOLVEMENT_FRACTION:
                    coverage.setdefault(track_id, {})[slot["id"]] = frac
                if frac >= settings.SLOT_OCCUPANCY_FRACTION:
                    occupants[slot["id"]].append((frac, det))

        # --- Per-vehicle verdict -------------------------------------------
        assignments = {}
        for track_id, slot_fracs in coverage.items():
            ranked = sorted(slot_fracs.items(), key=lambda kv: kv[1], reverse=True)
            best_slot, best_frac = ranked[0]

            # Straddling: two or more slots each hold a real share of the
            # vehicle, and none of them holds enough to call it "parked there".
            significant = [sid for sid, f in ranked
                           if f >= settings.SLOT_INVOLVEMENT_FRACTION]
            if len(significant) >= 2 and best_frac < settings.SLOT_DOMINANT_FRACTION:
                assignments[track_id] = {
                    "status": "straddling",
                    "slot_id": best_slot,
                    "slot_ids": significant,
                    "coverage": slot_fracs,
                }
            else:
                assignments[track_id] = {
                    "status": "parked",
                    "slot_id": best_slot,
                    "slot_ids": [best_slot],
                    "coverage": slot_fracs,
                }

        results = []
        for slot, points_px, slot_poly in slot_polys:
            sid = slot["id"]
            here = sorted(occupants[sid], key=lambda t: t[0], reverse=True)
            dominant = here[0][1] if here else None
            results.append({
                "id": sid,
                "points": slot["points"],
                "points_px": points_px,
                "occupied": bool(here),
                "vehicle_type": dominant.vehicle_type if dominant else None,
                "track_id": dominant.track_id if dominant else None,
                "track_ids": [d.track_id for _, d in here],
            })
        return results, assignments


# Singleton used across the app
slot_manager = SlotManager()
