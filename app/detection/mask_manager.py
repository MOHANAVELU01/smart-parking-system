"""
Polygon Focus Zone Manager.

Admins draw polygon "mask zones" on each camera's live view. These zones act
as INCLUSION areas (Focus Areas). Before running detection, everything OUTSIDE
the drawn polygons is blacked out. This removes false positives from roads,
sky, or neighboring camera views.

Storage format (masks.json):
{
    "cam1": [
        {
            "id": "mask1",
            "points": [[0.1, 0.05], [0.4, 0.05], [0.4, 0.3], [0.1, 0.3]]
        }
    ],
    "cam2": [ ... ]
}
Points are stored as fractions of frame width/height (0.0–1.0) so they
remain valid across different stream resolutions.
"""
import json
import os
import threading
import cv2
import numpy as np
from app.config import settings

_lock = threading.Lock()


def _load() -> dict:
    if not os.path.exists(settings.MASKS_CONFIG_PATH):
        return {}
    try:
        with open(settings.MASKS_CONFIG_PATH, "r") as f:
            return json.load(f)
    except Exception:
        return {}


def _save(data: dict):
    os.makedirs(os.path.dirname(settings.MASKS_CONFIG_PATH), exist_ok=True)
    with open(settings.MASKS_CONFIG_PATH, "w") as f:
        json.dump(data, f, indent=2)


class MaskManager:
    def __init__(self):
        with _lock:
            self._data: dict = _load()

    # ------------------------------------------------------------------ #
    # READ                                                                 #
    # ------------------------------------------------------------------ #
    def get_masks(self, cam_id: str) -> list[dict]:
        """Returns list of mask polygon dicts for a camera."""
        with _lock:
            return list(self._data.get(cam_id, []))

    # ------------------------------------------------------------------ #
    # WRITE                                                                #
    # ------------------------------------------------------------------ #
    def add_mask(self, cam_id: str, points: list[list[float]],
                 zone_type: str = "include") -> str:
        """Add a zone polygon and return its generated ID.

        zone_type is "include" (focus here) or "exclude" (never look here).
        """
        zone_type = "exclude" if zone_type == "exclude" else "include"
        with _lock:
            cam_masks = self._data.setdefault(cam_id, [])
            mask_id = f"mask{len(cam_masks) + 1}"
            # Ensure no duplicate ID
            existing_ids = {m["id"] for m in cam_masks}
            i = 1
            while mask_id in existing_ids:
                i += 1
                mask_id = f"mask{i}"
            cam_masks.append({"id": mask_id, "points": points, "type": zone_type})
            _save(self._data)
        return mask_id

    def get_zones(self, cam_id: str, zone_type: str) -> list[dict]:
        """Zones of one kind. Untyped legacy zones count as include."""
        if zone_type == "exclude":
            return [m for m in self.get_masks(cam_id) if m.get("type") == "exclude"]
        return [m for m in self.get_masks(cam_id)
                if m.get("type", "include") != "exclude"]

    def delete_mask(self, cam_id: str, mask_id: str) -> bool:
        """Removes an exclusion polygon by ID. Returns True if found."""
        with _lock:
            cam_masks = self._data.get(cam_id, [])
            before = len(cam_masks)
            self._data[cam_id] = [m for m in cam_masks if m["id"] != mask_id]
            changed = len(self._data[cam_id]) < before
            if changed:
                _save(self._data)
        return changed

    def clear_masks(self, cam_id: str):
        """Removes ALL exclusion polygons for a camera."""
        with _lock:
            self._data[cam_id] = []
            _save(self._data)

    # ------------------------------------------------------------------ #
    # CONTAINMENT TEST                                                     #
    # ------------------------------------------------------------------ #
    def containment_fraction(self, cam_id: str, box: tuple,
                             frame_width: int, frame_height: int,
                             samples: int = 5) -> float:
        """How much of a vehicle's ground footprint sits inside the focus area.

        Used to judge parking on cameras where no slots are drawn: the focus
        polygon itself is the permitted parking zone, so a vehicle hanging out
        of it is badly parked.

        Only the BOTTOM of the box is sampled. That is where the vehicle meets
        the ground; using the whole box would penalise a tall bus whose roof
        overhangs a zone its wheels are comfortably inside.

        Returns 0.0-1.0. Returns 1.0 when no focus area is defined, so callers
        treat "no zone configured" as "nothing to violate".
        """
        # Only INCLUDE zones define where parking is permitted. An exclude zone
        # means "don't look here", not "don't park here".
        masks = self.get_zones(cam_id, "include")
        if not masks:
            return 1.0

        x1, y1, x2, y2 = box
        if x2 <= x1 or y2 <= y1:
            return 1.0

        polys = []
        for mask in masks:
            pts = mask.get("points") or []
            if len(pts) >= 3:
                polys.append(np.array(
                    [[p[0] * frame_width, p[1] * frame_height] for p in pts],
                    dtype=np.float32))
        if not polys:
            return 1.0

        # Sample a grid across the bottom quarter of the box.
        foot_top = y1 + (y2 - y1) * 0.75
        inside = total = 0
        for i in range(samples):
            px = x1 + (x2 - x1) * (i + 0.5) / samples
            for j in range(max(2, samples // 2)):
                py = foot_top + (y2 - foot_top) * (j + 0.5) / max(2, samples // 2)
                total += 1
                for poly in polys:
                    if cv2.pointPolygonTest(poly, (float(px), float(py)), False) >= 0:
                        inside += 1
                        break
        return inside / float(total) if total else 1.0

    # ------------------------------------------------------------------ #
    # TRUNCATION TEST                                                      #
    # ------------------------------------------------------------------ #
    def straddles_focus_edge(self, cam_id: str, box: tuple,
                             frame_width: int, frame_height: int) -> bool:
        """True if this detection is cut by the focus-area boundary.

        apply_focus_mask() blacks out everything outside the focus polygons
        BEFORE inference, so a vehicle only partly inside the focus area is
        physically cut in the image YOLO sees. The model then boxes just the
        visible fragment -- e.g. a van's driver cab -- and any classification
        rule that reasons from size or shape is being fed a partial vehicle.

        Detected by testing the box corners: if some fall inside the focus
        polygons and some outside, the box spans the boundary.
        """
        masks = self.get_zones(cam_id, "include")
        if not masks:
            return False

        x1, y1, x2, y2 = box
        corners = [(x1, y1), (x2, y1), (x1, y2), (x2, y2)]

        inside_count = 0
        for cx, cy in corners:
            for mask in masks:
                pts = mask.get("points") or []
                if len(pts) < 3:
                    continue
                poly = np.array([[p[0] * frame_width, p[1] * frame_height]
                                 for p in pts], dtype=np.float32)
                if cv2.pointPolygonTest(poly, (float(cx), float(cy)), False) >= 0:
                    inside_count += 1
                    break

        # All in or all out = not straddling. Anything between = cut.
        return 0 < inside_count < len(corners)

    # ------------------------------------------------------------------ #
    # APPLY FOCUS MASK TO IMAGE                                          #
    # ------------------------------------------------------------------ #
    def focus_roi(self, cam_id: str, frame_width: int, frame_height: int,
                  pad: int = 8):
        """Bounding box of the include zones as (x1, y1, x2, y2), or None.

        Masking alone blacks out the pixels OUTSIDE the focus area but still
        hands the detector a full-size frame, so the model spends exactly as
        much time as before -- most of it on black. Cropping to this rectangle
        first means the excluded region is never processed at all.

        It also makes small objects easier to find: the detector scales its
        input to a fixed size, so a crop covering a quarter of the frame gives
        each bike roughly double the pixels it had before. That is a real
        accuracy gain in a dense lot, not just a speed one.

        Returns None when no include zone is drawn, which the caller reads as
        "process the whole frame".
        """
        masks = self.get_zones(cam_id, "include")
        if not masks:
            return None

        xs1, ys1, xs2, ys2 = [], [], [], []
        for m in masks:
            pts = m.get("points") or []
            if len(pts) < 3:
                continue
            xs = [p[0] * frame_width for p in pts]
            ys = [p[1] * frame_height for p in pts]
            xs1.append(min(xs)); xs2.append(max(xs))
            ys1.append(min(ys)); ys2.append(max(ys))
        if not xs1:
            return None

        # Pad slightly: a vehicle touching the boundary keeps some context, and
        # a box clipped exactly at the edge reads as truncated.
        x1 = max(0, int(min(xs1)) - pad)
        y1 = max(0, int(min(ys1)) - pad)
        x2 = min(frame_width, int(max(xs2)) + pad)
        y2 = min(frame_height, int(max(ys2)) + pad)

        # Too small to be worth cropping (and risky for the model's stride).
        if x2 - x1 < 64 or y2 - y1 < 64:
            return None
        # Covers essentially the whole frame -- cropping would buy nothing.
        if (x2 - x1) * (y2 - y1) >= 0.95 * frame_width * frame_height:
            return None
        return (x1, y1, x2, y2)

    def apply_focus_mask(self, cam_id: str, frame: np.ndarray) -> np.ndarray:
        """Black out everything the detector should not waste time on.

        Two kinds of zone, both stored in masks.json and distinguished by
        "type":

          include  (focus area)   -- only these regions are kept. When any
                                     include zone exists, everything outside
                                     every include zone is blacked out.
          exclude  (ignore area)  -- these regions are blacked out. Use for a
                                     public road, a neighbour's yard or swaying
                                     trees: areas that generate detections and
                                     tracking work with no parking value.

        Zones without a "type" are treated as include, so masks drawn before
        exclude zones existed keep behaving exactly as they did.
        """
        masks = self.get_masks(cam_id)
        if not masks:
            return frame  # No masks defined, return original frame

        h, w = frame.shape[:2]
        includes = [m for m in masks if m.get("type", "include") != "exclude"]
        excludes = [m for m in masks if m.get("type") == "exclude"]

        def _poly(mask):
            pts = mask.get("points") or []
            if len(pts) < 3:
                return None
            return np.array([[p[0] * w, p[1] * h] for p in pts], dtype=np.int32)

        # Start from the include zones, or the whole frame when only exclude
        # zones are drawn -- "ignore the road" must not imply "ignore
        # everything else too".
        if includes:
            canvas = np.zeros((h, w), dtype=np.uint8)
            for m in includes:
                poly = _poly(m)
                if poly is not None:
                    cv2.fillPoly(canvas, [poly], 255)
        else:
            canvas = np.full((h, w), 255, dtype=np.uint8)

        # Exclusions are punched out last so they always win over an overlapping
        # focus area: the more specific instruction is "don't look here".
        for m in excludes:
            poly = _poly(m)
            if poly is not None:
                cv2.fillPoly(canvas, [poly], 0)

        return cv2.bitwise_and(frame, frame, mask=canvas)

# Module-level singleton
mask_manager = MaskManager()
