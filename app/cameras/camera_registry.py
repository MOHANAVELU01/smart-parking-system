"""
Camera registry.

Persists the camera list to disk and handles adding/removing cameras
at runtime. Added support for enable/disable and editing camera configs.
"""
import json
import os
import re
import threading
import uuid
from app.config import settings

_lock = threading.Lock()


def _load_all() -> list[dict]:
    if os.path.exists(settings.CAMERAS_CONFIG_PATH):
        with open(settings.CAMERAS_CONFIG_PATH, "r") as f:
            cameras = json.load(f)
            # Ensure new fields exist on old configs
            for cam in cameras:
                if "enabled" not in cam:
                    cam["enabled"] = True
            return cameras
            
    # First run: seed from settings.py, then immediately persist
    seeded = list(settings.CAMERAS)
    for cam in seeded:
        if "enabled" not in cam:
            cam["enabled"] = True
    _save_all(seeded)
    return seeded


def _save_all(cameras: list[dict]):
    os.makedirs(os.path.dirname(settings.CAMERAS_CONFIG_PATH), exist_ok=True)
    with open(settings.CAMERAS_CONFIG_PATH, "w") as f:
        json.dump(cameras, f, indent=2)


def _slugify_id(name: str) -> str:
    """Turns a camera name into a short, URL/key-safe id."""
    slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    return f"cam_{slug}" if slug else f"cam_{uuid.uuid4().hex[:8]}"


def _is_valid_url(url: str) -> bool:
    """Validates camera URL, allowing for USB cameras (integers)."""
    # Check if it's a digit (USB camera ID like "0" or "1")
    if url.isdigit():
        return True
    # Otherwise check for valid stream protocol
    return bool(re.match(r"^(rtsp|http|https)://", url, re.IGNORECASE))


class CameraRegistry:
    def __init__(self):
        self._cameras = _load_all()

    def list_cameras(self) -> list[dict]:
        with _lock:
            return list(self._cameras)

    def get(self, cam_id: str) -> dict | None:
        with _lock:
            return next((c for c in self._cameras if c["id"] == cam_id), None)

    def add(self, name: str, url: str) -> dict:
        name = name.strip()
        url = url.strip()
        if not name:
            raise ValueError("Camera name is required.")
        if not url:
            raise ValueError("Camera URL is required.")
        if not _is_valid_url(url):
            raise ValueError("Camera URL must start with rtsp://, http://, or https://, or be a USB ID (e.g., 0)")

        with _lock:
            existing_ids = {c["id"] for c in self._cameras}
            cam_id = _slugify_id(name)
            if cam_id in existing_ids:
                cam_id = f"{cam_id}_{uuid.uuid4().hex[:4]}"

            new_cam = {"id": cam_id, "name": name, "url": url, "enabled": True}
            self._cameras.append(new_cam)
            _save_all(self._cameras)
            return new_cam

    def update(self, cam_id: str, name: str, url: str, enabled: bool = True) -> dict | None:
        name = name.strip()
        url = url.strip()
        if not name:
            raise ValueError("Camera name is required.")
        if not url:
            raise ValueError("Camera URL is required.")
        if not _is_valid_url(url):
            raise ValueError("Camera URL must start with rtsp://, http://, or https://, or be a USB ID (e.g., 0)")

        with _lock:
            for i, c in enumerate(self._cameras):
                if c["id"] == cam_id:
                    self._cameras[i] = {
                        "id": cam_id, 
                        "name": name, 
                        "url": url, 
                        "enabled": enabled
                    }
                    _save_all(self._cameras)
                    return self._cameras[i]
            return None

    def set_enabled(self, cam_id: str, enabled: bool) -> bool:
        with _lock:
            for c in self._cameras:
                if c["id"] == cam_id:
                    c["enabled"] = enabled
                    _save_all(self._cameras)
                    return True
            return False

    def remove(self, cam_id: str) -> bool:
        with _lock:
            before = len(self._cameras)
            self._cameras = [c for c in self._cameras if c["id"] != cam_id]
            removed = len(self._cameras) < before
            if removed:
                _save_all(self._cameras)
            return removed


camera_registry = CameraRegistry()
