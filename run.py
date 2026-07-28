"""
Entry point. Run with: python run.py  (or launch parking-system.exe)
"""
import multiprocessing
import sys
import warnings

# Ultralytics builds its dataloader with pin_memory=True unconditionally, so on
# a CPU-only machine torch warns on every inference. It is advisory -- torch
# just skips pinned memory -- but it fired several times a second and made the
# log unreadable. Filtered here, before the model is imported, so it never
# reaches the console; genuine warnings still show.
warnings.filterwarnings("ignore", message=".*pin_memory.*no accelerator.*")

from app.main import app, start_system
from app.config import settings

if __name__ == "__main__":
    # PyInstaller re-executes the .exe to spawn child processes; without this
    # the app would recursively relaunch itself instead of starting workers.
    multiprocessing.freeze_support()

    # Regenerate mediamtx.yml from the current camera list and exit. Kept as a
    # flag rather than done on every boot so an operator's hand-tuned config is
    # never silently overwritten. See MEDIAMTX.md.
    if "--write-mediamtx-config" in sys.argv:
        from app.cameras import mediamtx
        from app.cameras.camera_registry import camera_registry
        path = mediamtx.write_config(camera_registry.list_cameras())
        print(f"\n  Wrote {path}")
        print(f"  Start MediaMTX with:  mediamtx {path}")
        print(f"  Then run the app with MEDIAMTX_ENABLED=1\n")
        sys.exit(0)

    start_system()
    print(f"\n  Hardware tier : {settings.HW_TIER}")
    print(f"  Detected      : {settings.HW_NOTE}")
    print(f"  Running       : {settings.MODEL_PATH} @ {settings.DETECTION_INPUT_WIDTH}px "
          f"on {settings.DEVICE}, tracker {settings.TRACKER_CONFIG}")
    print(f"\n  Dashboard running at http://localhost:{settings.PORT}")
    print(f"  (or http://<this-machine-ip>:{settings.PORT} from another device on your network)\n")
    app.run(host=settings.HOST, port=settings.PORT, debug=settings.DEBUG, threaded=True)
