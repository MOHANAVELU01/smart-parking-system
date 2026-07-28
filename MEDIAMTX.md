# MediaMTX / WebRTC streaming

Optional. Without it the app runs exactly as before, on direct RTSP + MJPEG.
Turning it on removes the biggest cost in the streaming path.

## What changes

**Before** — the server burned the overlay into every frame and re-encoded a
JPEG *per connected client*:

```
camera --RTSP--> OpenCV decode --> YOLO --> draw boxes --> JPEG encode
        --> WebSocket --> browser <img>
```

Two admins watching two cameras meant four JPEG encodes per frame, server-side,
plus four decodes in the browsers — to move box coordinates that amount to
under a kilobyte.

**After** — MediaMTX holds the one connection to each camera and fans it out.
The browser gets compressed video over WebRTC (hardware-decoded) and draws the
boxes itself on a canvas:

```
camera --RTSP--> MediaMTX --+--RTSP--> OpenCV decode --> YOLO --> box JSON
                            |                                       |
                            +--WebRTC-> browser <video>        WebSocket
                                             + <canvas> <-----------+
```

The per-client JPEG encode and decode disappear. Measured on this project's
overlay payload: **913 bytes** of JSON per frame carrying 3 tracks and 2 slots,
versus a re-encoded frame per client.

It also means each camera sees exactly **one** RTSP connection regardless of how
many viewers there are, which matters — cheap NVRs handle concurrent RTSP
clients badly.

## Setup

MediaMTX is a single binary and is **not bundled** with this project.

1. Download it from https://github.com/bluenviron/mediamtx/releases
   (`mediamtx_vX.Y.Z_windows_amd64.zip`) and unzip somewhere on PATH.

2. Generate a config from the cameras currently in the dashboard:

   ```
   python run.py --write-mediamtx-config
   ```

   This writes `mediamtx.yml` in the project root, one path per enabled RTSP
   camera. Re-run it after adding or removing a camera — it overwrites the file,
   so put any hand-tuning back afterwards.

3. Start MediaMTX:

   ```
   mediamtx mediamtx.yml
   ```

4. Start the app with the integration enabled:

   ```
   set MEDIAMTX_ENABLED=1
   python run.py
   ```

## Viewing from another machine

`MEDIAMTX_PUBLIC_HOST` must be set to this machine's LAN IP, or the browser will
try to reach MediaMTX at its own `127.0.0.1` and get nothing:

```
set MEDIAMTX_PUBLIC_HOST=192.168.0.50
```

## Settings

| Variable | Default | Purpose |
|---|---|---|
| `MEDIAMTX_ENABLED` | `0` | Master switch. `1` to use MediaMTX. |
| `MEDIAMTX_HOST` | `127.0.0.1` | Where the **server** reaches MediaMTX. |
| `MEDIAMTX_PUBLIC_HOST` | *(unset)* | Where the **browser** reaches it. Required for LAN access. |
| `MEDIAMTX_RTSP_PORT` | `8554` | MediaMTX RTSP republish port. |
| `MEDIAMTX_WEBRTC_PORT` | `8889` | MediaMTX WebRTC/WHEP port. |

Overlay push rate is `OVERLAY_PUSH_FPS` in `app/config/settings.py` (default 12).
Raising it past `DETECTION_FPS` gains nothing — there is no new geometry to send.

## Falling back

The app probes MediaMTX's WebRTC port on each page load (`/api/stream_config`).
If it is not reachable, that camera silently uses the MJPEG path instead. So:

- MediaMTX not installed → MJPEG, no configuration needed.
- MediaMTX crashes while running → next page load falls back automatically.
- WebRTC negotiation fails in an unusual browser → `webrtc_view.js` catches it
  and falls back for that tile.

USB cameras (a numeric URL like `0`) always bypass MediaMTX — there is no RTSP
stream to ingest.

## Verification status

The config generation, URL resolution, mode selection, overlay websocket and the
MJPEG fallback are all covered by tests run against the app. **Live WebRTC
playback was not verified** — that needs the MediaMTX binary and the physical
cameras, neither of which was available in the development environment. Test the
WebRTC path on the real deployment before relying on it; the fallback means a
failure degrades to the old behaviour rather than a blank screen.
