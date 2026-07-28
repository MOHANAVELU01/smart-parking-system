"""
Low-latency capture for direct-IP cameras, NVR channels, and USB cameras.

A dedicated background thread keeps the network stream DRAINED (so the frame we
hand out is the most recent one, not a buffered old one) while DECODING only at
the rate the rest of the app needs. Decode is the expensive step, so decoding a
15 FPS subset of a 25-30 FPS camera is a real CPU saving on a machine with no
GPU -- and that saving is what keeps the video smooth.

Source types, all handled the same way once opened:
  * NVR channel   rtsp://user:pass@nvr-ip/cam/realmonitor?channel=N&subtype=M
  * direct camera rtsp://user:pass@cam-ip:554/...  or  http://cam-ip/...mjpg
  * USB           an integer index like "0"
"""
import cv2
import threading
import time
import logging

from app.config import settings

logger = logging.getLogger("camera")

# Opening a capture briefly swaps a process-wide env var (the only way OpenCV
# accepts per-stream FFmpeg options), so opens must not overlap.
_open_lock = threading.Lock()


def source_kind(url: str) -> str:
    """Classify a source (Direct IP, NVR channel, HTTP, USB) so it can be logged and tuned."""
    if not url:
        return "none"
    if url.isdigit():
        return "usb"
    low = url.lower()
    if low.startswith("http"):
        return "http"
    if any(k in low for k in ["channel=", "realmonitor", "streaming/channels", "unicast/c", "/ch0", "/ch1"]):
        return "nvr"
    return "rtsp"


def _ffmpeg_options_for(kind: str) -> str:
    return settings.FFMPEG_HTTP_OPTIONS if kind == "http" else settings.FFMPEG_RTSP_OPTIONS


class CameraStream:
    def __init__(self, cam_id: str, name: str, url: str, enabled: bool = True):
        self.cam_id = cam_id
        self.name = name
        self.url = url
        self.enabled = enabled

        self._capture = None
        self._lock = threading.Lock()
        self._latest_frame = None
        self._latest_frame_time = 0.0
        self._frame_count = 0

        self._running = False
        self._thread = None
        self._connected = False
        self._last_error = None
        self._reconnect_delay = 2.0

    def update_config(self, name: str, url: str, enabled: bool):
        with self._lock:
            needs_restart = (self.url != url or self.enabled != enabled)
            self.name = name
            self.url = url
            self.enabled = enabled
            
        if needs_restart:
            if self._running:
                self.stop()
            if self.enabled and self.url:
                self.start()

    def start(self):
        if not self.url:
            logger.info(f"[{self.cam_id}] has no URL configured yet -- not starting")
            return
        if not self.enabled:
            logger.info(f"[{self.cam_id}] is disabled -- not starting")
            return
            
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        logger.info(f"[{self.cam_id}] capture thread started")

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=3)
        if self._capture:
            self._capture.release()
        self._connected = False
        logger.info(f"[{self.cam_id}] capture thread stopped")

    def read_url(self) -> str:
        """The URL this stream actually opens.

        With MediaMTX enabled this is its local republish rather than the
        camera itself, so the camera sees exactly one connection no matter how
        many consumers there are -- cheap NVRs cope badly with several.
        Falls back to the camera URL when MediaMTX is off or unreachable.
        """
        from app.cameras import mediamtx
        return mediamtx.source_url_for(self.cam_id, self.url)

    def _open(self):
        url = self.read_url()
        kind = source_kind(url)

        if kind == "usb":
            cap = cv2.VideoCapture(int(url))
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            return cap

        # OpenCV only reads FFmpeg options from this env var, and only at the
        # moment VideoCapture is constructed. Set the source-appropriate options
        # under a lock so two cameras opening at once cannot read each other's.
        with _open_lock:
            import os
            prev = os.environ.get("OPENCV_FFMPEG_CAPTURE_OPTIONS")
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = _ffmpeg_options_for(kind)
            try:
                cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
            finally:
                if prev is None:
                    os.environ.pop("OPENCV_FFMPEG_CAPTURE_OPTIONS", None)
                else:
                    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = prev

        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _run(self):
        # Exponential backoff: a transient blip recovers in ~2s, but a dead
        # channel is not retried every 2s forever (which spammed the log and
        # kept a doomed FFmpeg connection attempt running constantly).
        delay = self._reconnect_delay
        max_delay = 30.0
        decode_interval = 1.0 / max(1, settings.CAPTURE_DECODE_FPS)

        while self._running:
            try:
                self._capture = self._open()
                if not self._capture.isOpened():
                    raise ConnectionError(f"could not open stream: {self.read_url()}")

                self._connected = True
                self._last_error = None
                delay = self._reconnect_delay          # reset backoff on success
                last_decode = 0.0
                logger.info(f"[{self.cam_id}] connected ({source_kind(self.read_url())})")

                while self._running:
                    # grab() demuxes one packet WITHOUT decoding -- cheap, and it
                    # keeps the socket buffer drained so we stay on the live edge
                    # of the stream instead of falling behind.
                    if not self._capture.grab():
                        raise ConnectionError("frame grab failed (stream dropped)")

                    now = time.time()
                    if now - last_decode < decode_interval:
                        continue                       # skip the costly decode

                    # retrieve() decodes the frame we just grabbed. Doing this at
                    # CAPTURE_DECODE_FPS instead of the camera's full rate is the
                    # main CPU saving.
                    ok, frame = self._capture.retrieve()
                    if not ok or frame is None:
                        continue
                    last_decode = now

                    with self._lock:
                        self._latest_frame = frame
                        self._latest_frame_time = now
                        self._frame_count += 1

            except Exception as e:
                self._connected = False
                self._last_error = str(e)
                logger.warning(f"[{self.cam_id}] error: {e} — reconnecting in {delay:.0f}s")
                if self._capture:
                    self._capture.release()
                    self._capture = None
                # Sleep in short slices so stop() is honoured promptly.
                waited = 0.0
                while self._running and waited < delay:
                    time.sleep(0.1)
                    waited += 0.1
                delay = min(delay * 2, max_delay)

    def get_latest_frame(self, copy: bool = True):
        with self._lock:
            if self._latest_frame is None:
                return None, None
            age = time.time() - self._latest_frame_time
            frame = self._latest_frame.copy() if copy else self._latest_frame
            return frame, age

    @property
    def status(self):
        return {
            "id": self.cam_id,
            "name": self.name,
            "enabled": getattr(self, "enabled", True),
            "connected": self._connected,
            "last_error": self._last_error,
            "frame_count": self._frame_count,
        }


class CameraManager:
    def __init__(self, camera_configs):
        self.streams: dict[str, CameraStream] = {}
        self._lock = threading.Lock()
        for cfg in camera_configs:
            enabled = cfg.get("enabled", True)
            self.streams[cfg["id"]] = CameraStream(cfg["id"], cfg["name"], cfg["url"], enabled)

    def start_all(self):
        for s in self.streams.values():
            if s.url and getattr(s, "enabled", True):
                s.start()

    def stop_all(self):
        for s in self.streams.values():
            s.stop()

    def get(self, cam_id: str) -> CameraStream | None:
        return self.streams.get(cam_id)

    def all_status(self):
        return [s.status for s in self.streams.values()]

    def add_camera(self, cam_id: str, name: str, url: str, enabled: bool = True) -> CameraStream:
        with self._lock:
            stream = CameraStream(cam_id, name, url, enabled)
            self.streams[cam_id] = stream
        if url and enabled:
            stream.start()
        return stream
        
    def update_camera(self, cam_id: str, name: str, url: str, enabled: bool = True) -> CameraStream | None:
        stream = self.get(cam_id)
        if stream:
            stream.update_config(name, url, enabled)
        return stream

    def remove_camera(self, cam_id: str) -> bool:
        with self._lock:
            stream = self.streams.pop(cam_id, None)
        if stream is None:
            return False
        stream.stop()
        return True
