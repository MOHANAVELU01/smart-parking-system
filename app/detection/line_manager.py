"""
Counting line manager (Batch A — Module: Counting Line Editor backend).

Each camera has exactly one counting line. It is stored as:
    {"orientation": "horizontal"|"vertical", "position": 0.0-1.0}

"position" is a fraction of frame height (horizontal line) or frame width
(vertical line) — same normalized-coordinate approach used for parking
slots, so the line stays valid if camera resolution changes.

The editor enforces axis-locked dragging (a horizontal line can only move
up/down, a vertical line can only move left/right) — that constraint is
enforced in the frontend JS (since it's a UI interaction rule), but this
file is the source of truth that gets read/written.
"""
import json
import os
import threading
from app.config import settings

_lock = threading.Lock()


def _default_line():
    return {
        "orientation": settings.DEFAULT_LINE_ORIENTATION,
        "position": settings.DEFAULT_LINE_POSITION,
    }


def _load_all():
    if not os.path.exists(settings.LINES_CONFIG_PATH):
        return {}
    with open(settings.LINES_CONFIG_PATH, "r") as f:
        return json.load(f)


def _save_all(data):
    os.makedirs(os.path.dirname(settings.LINES_CONFIG_PATH), exist_ok=True)
    with open(settings.LINES_CONFIG_PATH, "w") as f:
        json.dump(data, f, indent=2)


class LineManager:
    def __init__(self):
        self._data = _load_all()

    def get_line(self, cam_id: str) -> dict:
        with _lock:
            return self._data.get(cam_id, _default_line())

    def set_line(self, cam_id: str, orientation: str, position: float):
        if orientation not in ("horizontal", "vertical"):
            raise ValueError(f"invalid orientation: {orientation}")
        position = max(0.0, min(1.0, float(position)))
        with _lock:
            self._data[cam_id] = {"orientation": orientation, "position": position}
            _save_all(self._data)

    def all_lines(self, cam_ids: list[str] | None = None) -> dict:
        """Returns the line config for each given camera id, filling in
        defaults for any camera not yet customized. cam_ids should come from
        the live camera registry (app.cameras.camera_registry) rather than
        the old static settings.CAMERAS, since cameras can now be added/
        removed at runtime."""
        with _lock:
            if cam_ids is None:
                # No specific list given: just return whatever has been
                # explicitly configured so far (no synthesized defaults for
                # cameras we don't know about).
                return dict(self._data)
            result = {}
            for cam_id in cam_ids:
                result[cam_id] = self._data.get(cam_id, _default_line())
            return result


# Singleton used across the app, same pattern as slot_manager.
line_manager = LineManager()
