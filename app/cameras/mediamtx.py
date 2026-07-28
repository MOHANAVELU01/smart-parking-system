"""
MediaMTX integration.

WHY THIS EXISTS
---------------
The original design pointed every consumer straight at the camera's RTSP URL,
and rendered the browser stream server-side:

    camera --RTSP--> OpenCV decode --> YOLO --> draw overlay --> JPEG encode
            --> WebSocket --> browser <img>

That burns a full JPEG encode per camera PER CONNECTED CLIENT, and a matching
decode in every browser, purely to move boxes that are a few hundred bytes of
geometry. It also opens one RTSP connection per consumer, which cheap NVRs
handle badly.

With MediaMTX in front:

    camera --RTSP--> MediaMTX --+--RTSP--> OpenCV decode --> YOLO --> box JSON
                                |                                        |
                                +--WebRTC-> browser <video>        WebSocket
                                                 + <canvas> <----------- +

MediaMTX holds the single connection to each camera and fans it out. The
browser receives the video as WebRTC (already compressed, hardware-decoded, sub-
second) and draws the overlay itself on a canvas from ~2KB of JSON. The
per-client JPEG encode/decode disappears entirely.

MediaMTX is an external binary and is NOT bundled here. When it is not running,
everything falls back to the original direct-RTSP + MJPEG path, so the app
still works on a machine where MediaMTX was never installed.
"""
import os
import logging

from app.config import settings

logger = logging.getLogger("mediamtx")


# Suffix for the low-resolution browser-preview path.
_SUB_SUFFIX = "_sub"


def _path_name(cam_id: str) -> str:
    """MediaMTX path names must be URL-safe; camera ids already are, but a path
    cannot start with a slash or contain one."""
    return cam_id.replace("/", "_").strip("_")


def publish_url(cam_id: str) -> str:
    """RTSP URL the DETECTION PIPELINE reads from (MediaMTX's local republish).

    Reading here rather than from the camera means MediaMTX owns the single
    upstream connection no matter how many things want the feed.
    """
    return f"rtsp://{settings.MEDIAMTX_HOST}:{settings.MEDIAMTX_RTSP_PORT}/{_path_name(cam_id)}"


def substream_url(camera_url: str) -> str:
    """The camera's LOW-RESOLUTION sub-stream URL, or "" if it has none.

    Supports:
      * Dahua / CP-Plus: subtype=0 -> subtype=1
      * Hikvision / HiLook: /Streaming/Channels/X01 -> /Streaming/Channels/X02 (e.g. 101->102, 301->302)
      * Uniview NVR: /s0/ -> /s1/
      * Generic RTSP: stream=0 -> stream=1, stream0 -> stream1, main -> sub
    """
    if not camera_url:
        return ""
    low = camera_url.lower()

    # 1. Dahua / CP-Plus
    if "subtype=0" in low:
        return camera_url.replace("subtype=0", "subtype=1")

    # 2. Hikvision / HiLook (e.g. /Streaming/Channels/101 -> /Streaming/Channels/102)
    import re
    match = re.search(r'(/Streaming/Channels/\d+0)1', camera_url, re.IGNORECASE)
    if match:
        prefix = match.group(1)
        return camera_url.replace(prefix + "1", prefix + "2")

    # 3. Uniview NVR (/unicast/c3/s0/live -> /unicast/c3/s1/live)
    if "/s0/" in low:
        return camera_url.replace("/s0/", "/s1/")

    # 4. Generic parameters (stream=0 -> stream=1, stream0 -> stream1, main -> sub)
    if "stream=0" in low:
        return camera_url.replace("stream=0", "stream=1")
    if "stream0" in low and "stream1" not in low:
        return camera_url.replace("stream0", "stream1")
    if "main" in low and "sub" not in low:
        return camera_url.replace("main", "sub")

    return ""



def has_substream(cam_id: str) -> bool:
    """True if a low-res preview path was generated for this camera."""
    if not settings.MEDIAMTX_PREVIEW_SUBSTREAM:
        return False
    try:
        from app.cameras.camera_registry import camera_registry
        cam = camera_registry.get(cam_id)
    except Exception:
        return False
    return bool(cam and substream_url((cam.get("url") or "").strip()))


def whep_url(cam_id: str) -> str:
    """WHEP endpoint the BROWSER negotiates WebRTC against.

    Returned to the page rather than hardcoded in JS because the browser may be
    on another machine, where "localhost" would point at the wrong host.

    Points at the low-res sub-stream path when the camera has one, so the
    preview stays smooth while DETECTION keeps reading the full-resolution
    main stream via publish_url().
    """
    host = settings.MEDIAMTX_PUBLIC_HOST or settings.MEDIAMTX_HOST
    path = _path_name(cam_id)
    if has_substream(cam_id):
        path = f"{path}{_SUB_SUFFIX}"
    return f"http://{host}:{settings.MEDIAMTX_WEBRTC_PORT}/{path}/whep"


def source_url_for(cam_id: str, camera_url: str) -> str:
    """Where the pipeline should actually read this camera from.

    MediaMTX when it's enabled, the camera directly otherwise. A USB camera
    (numeric url like "0") always bypasses MediaMTX -- there is no RTSP to
    ingest and MediaMTX has nothing to add.
    """
    if not settings.MEDIAMTX_ENABLED:
        return camera_url
    if not camera_url or camera_url.isdigit():
        return camera_url
    return publish_url(cam_id)


def build_config(cameras: list[dict]) -> str:
    """Render a mediamtx.yml that ingests every configured RTSP camera.

    `sourceOnDemand: no` keeps each camera connected even with no viewer, so the
    detection pipeline never waits for a stream to spin up -- and so counting
    does not silently stop the moment the last browser tab closes.
    """
    lines = [
        "# GENERATED by app/cameras/mediamtx.py -- edit the camera list in the",
        "# dashboard, then regenerate. Manual edits here are overwritten.",
        "",
        "logLevel: info",
        "",
        f"rtspAddress: :{settings.MEDIAMTX_RTSP_PORT}",
        "",
        "webrtc: yes",
        f"webrtcAddress: :{settings.MEDIAMTX_WEBRTC_PORT}",
        # The browser page and MediaMTX are different origins (different ports),
        # so WHEP requests are cross-origin and need this to work at all.
        "webrtcAllowOrigin: '*'",
        "",
        # Not used by this app, but harmless and useful for debugging with VLC.
        "hls: no",
        "rtmp: no",
        "srt: no",
        "",
        "paths:",
    ]

    added = 0
    for cam in cameras:
        url = (cam.get("url") or "").strip()
        if not url or url.isdigit():
            # USB cameras and unconfigured slots have no RTSP source to pull.
            continue
        if not cam.get("enabled", True):
            continue
        lines.append(f"  {_path_name(cam['id'])}:")
        lines.append(f"    source: {url}")
        lines.append("    sourceOnDemand: no")
        lines.append("    sourceProtocol: tcp")
        added += 1

        # Low-res preview path for the browser. Pulled on demand, so it costs
        # nothing while nobody is watching, and it takes load off the main
        # stream that detection depends on.
        sub = substream_url(url) if settings.MEDIAMTX_PREVIEW_SUBSTREAM else ""
        if sub:
            lines.append(f"  {_path_name(cam['id'])}{_SUB_SUFFIX}:")
            lines.append(f"    source: {sub}")
            lines.append("    sourceOnDemand: yes")
            lines.append("    sourceProtocol: tcp")

    if added == 0:
        # An empty `paths:` mapping is invalid YAML for MediaMTX; give it a
        # placeholder so a config with no RTSP cameras still parses.
        lines.append("  # no RTSP cameras configured")
        lines.append("  none:")
        lines.append("    source: publisher")

    return "\n".join(lines) + "\n"


def write_config(cameras: list[dict], path: str = None) -> str:
    """Write mediamtx.yml next to the app and return its path."""
    path = path or settings.MEDIAMTX_CONFIG_PATH
    config = build_config(cameras)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(config)
    logger.info("Wrote MediaMTX config: %s", path)
    return path


def is_running(timeout: float = 0.7) -> bool:
    """True if something is listening on the MediaMTX WebRTC port.

    Used to decide whether to offer the browser the WebRTC path or fall back to
    MJPEG. A plain TCP connect keeps this cheap enough to call per page load.
    """
    import socket
    try:
        with socket.create_connection(
                (settings.MEDIAMTX_HOST, settings.MEDIAMTX_WEBRTC_PORT), timeout):
            return True
    except OSError:
        return False
