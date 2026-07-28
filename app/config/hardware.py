"""
Runtime hardware profiling -> detection quality tier.

Resolves the compute device and, from the actual capability of the machine,
picks the model / inference resolution / tracker that machine can afford.
The whole point is that one build runs everywhere: a laptop on integrated
graphics and an RTX workstation load the same binary and each gets settings
matched to what it can sustain.

Tiers, strongest first:

    gpu_high   CUDA, >=6GB VRAM   yolov8s @ 960px, BoT-SORT + FastSAM masks
    gpu_std    CUDA, <6GB VRAM    yolov8s @ 640px, BoT-SORT
    mps        Apple Silicon      yolov8s @ 640px, BoT-SORT
    cpu_high   >=8 cores, >=16GB  yolov8n @ 640px, ByteTrack
    cpu_low    anything less      yolov8n @ 480px, ByteTrack

A CPU-only torch build reports no CUDA even on a machine with an NVIDIA
card, so a cpu_* tier here may mean "no GPU" or "no CUDA in this build" --
DEVICE_NOTE carries which, since the fix differs (buy a GPU vs. reinstall
torch).
"""
import os
import sys

import torch

# Tolerances for "nominal" capacities -- see the comment in detect().
_NOMINAL_6GB = 5.6
_NOMINAL_16GB = 15.0

# Model weights live next to the code in a source checkout, but PyInstaller
# unpacks them to a temp dir it points sys._MEIPASS at, so a bare relative
# filename would miss.
_BUNDLE_DIR = getattr(sys, "_MEIPASS", None)
if _BUNDLE_DIR is None:
    _BUNDLE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def resource_path(name: str) -> str:
    """Absolute path to a bundled read-only asset (model weights, configs)."""
    return os.path.join(_BUNDLE_DIR, name)


def _cuda_vram_gb() -> float:
    # The attribute is total_memory, not total_mem -- an earlier typo here was
    # swallowed by the except and reported 0.0 VRAM, which silently demoted
    # every CUDA machine to gpu_std no matter how large the card.
    try:
        return torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    except Exception:
        return 0.0


def _total_ram_gb() -> float:
    try:
        import psutil
        return psutil.virtual_memory().total / (1024 ** 3)
    except Exception:
        # psutil is optional; assume a modest box rather than over-promising.
        return 8.0


def _cpu_cores() -> int:
    return os.cpu_count() or 4


def detect() -> dict:
    """Profile this machine and return its tier + matched detection settings."""
    cores = _cpu_cores()
    ram_gb = _total_ram_gb()

    if torch.cuda.is_available():
        vram_gb = _cuda_vram_gb()
        gpu_name = torch.cuda.get_device_name(0)
        # Thresholds sit just under the nominal figure: usable VRAM/RAM always
        # reports a little below what the spec sheet says (a "16GB" stick
        # reports ~15.7), so testing against the round number would exclude
        # exactly the machines the tier is meant to catch.
        high = vram_gb >= _NOMINAL_6GB
        return {
            "tier": "gpu_high" if high else "gpu_std",
            "device": "cuda",
            "model": "yolov8s.pt",
            "imgsz": 960 if high else 640,
            "dense_imgsz": 1280 if high else 960,
            "tracker": "botsort.yaml",
            "use_fastsam": high,
            "use_half": True,
            "ocr_gpu": True,
            "note": f"CUDA GPU: {gpu_name} ({vram_gb:.1f}GB VRAM), "
                    f"{cores} cores, {ram_gb:.0f}GB RAM",
        }

    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return {
            "tier": "mps",
            "device": "mps",
            "model": "yolov8s.pt",
            "imgsz": 640,
            "dense_imgsz": 960,
            "tracker": "botsort.yaml",
            "use_fastsam": False,   # FastSAM is unreliable on the MPS backend.
            "use_half": False,
            "ocr_gpu": False,
            "note": f"Apple Silicon GPU (MPS), {cores} cores, {ram_gb:.0f}GB RAM",
        }

    # No CUDA: either no NVIDIA card, or a CPU-only torch that can't see one.
    cuda_capable_build = torch.version.cuda is not None
    if cuda_capable_build:
        reason = "no CUDA GPU detected"
    else:
        reason = "this build has CPU-only PyTorch, so a GPU cannot be used"

    high = cores >= 8 and ram_gb >= _NOMINAL_16GB
    return {
        "tier": "cpu_high" if high else "cpu_low",
        "device": "cpu",
        "model": "yolov8n.pt",
        "imgsz": 640 if high else 480,
        "dense_imgsz": 960 if high else 640,
        "tracker": "bytetrack.yaml",
        "use_fastsam": False,
        "use_half": False,
        "ocr_gpu": False,
        "note": f"CPU ({reason}), {cores} cores, {ram_gb:.0f}GB RAM",
    }


def _apply_override(profile: dict) -> dict:
    """Honour PARKING_TIER=cpu_low|cpu_high|gpu_std|gpu_high|mps.

    Lets an operator pin a tier -- usually downward, to leave headroom on a
    machine doing other work, or to reproduce a low-spec site's behaviour.
    A tier can only be forced onto hardware that can actually run it: asking
    for a GPU tier without a usable CUDA device would fail at model load, so
    the request is refused and the detected profile kept.
    """
    wanted = os.environ.get("PARKING_TIER", "").strip().lower()
    if not wanted or wanted == profile["tier"]:
        return profile

    table = {
        "cpu_low":  {"device": "cpu",  "model": "yolov8n.pt", "imgsz": 480, "dense_imgsz": 640,
                     "tracker": "bytetrack.yaml", "use_fastsam": False, "use_half": False, "ocr_gpu": False},
        "cpu_high": {"device": "cpu",  "model": "yolov8n.pt", "imgsz": 640, "dense_imgsz": 960,
                     "tracker": "bytetrack.yaml", "use_fastsam": False, "use_half": False, "ocr_gpu": False},
        "mps":      {"device": "mps",  "model": "yolov8s.pt", "imgsz": 640, "dense_imgsz": 960,
                     "tracker": "botsort.yaml", "use_fastsam": False, "use_half": False, "ocr_gpu": False},
        "gpu_std":  {"device": "cuda", "model": "yolov8s.pt", "imgsz": 640, "dense_imgsz": 960,
                     "tracker": "botsort.yaml", "use_fastsam": False, "use_half": True, "ocr_gpu": True},
        "gpu_high": {"device": "cuda", "model": "yolov8s.pt", "imgsz": 960, "dense_imgsz": 1280,
                     "tracker": "botsort.yaml", "use_fastsam": True, "use_half": True, "ocr_gpu": True},
    }
    if wanted not in table:
        print(f"[hardware] PARKING_TIER={wanted!r} is not a known tier "
              f"({', '.join(table)}); using detected tier {profile['tier']}.")
        return profile

    forced = table[wanted]
    if forced["device"] != "cpu" and forced["device"] != profile["device"]:
        print(f"[hardware] PARKING_TIER={wanted!r} needs a {forced['device']} device, "
              f"which this machine does not have; using detected tier {profile['tier']}.")
        return profile

    forced = dict(forced)
    forced["tier"] = wanted
    forced["note"] = f"{profile['note']} [forced to {wanted} via PARKING_TIER]"
    return forced


PROFILE = _apply_override(detect())
