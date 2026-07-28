"""
Number plate OCR (Blacklist module — automatic plate text extraction).

Design choices:
  - EasyOCR is loaded lazily (on first actual use, not at app startup) for
    the same reason YOLO is lazy-loaded per camera in pipeline.py: this is
    only used when an admin uploads a blacklist photo, which may never
    happen in a given run -- there's no reason to pay EasyOCR's model-load
    time/memory cost for every app startup if it's never used that session.
  - Runs on CPU (settings.OCR_USE_GPU = False), matching this project's
    CPU-only deployment target. This is an acceptable place to be slow:
    OCR runs once per blacklist photo upload (an admin clicking "Save"),
    not continuously per video frame like detection/tracking.
  - This module does NOT try to locate the plate region within a larger
    vehicle photo first (no plate-detection model) -- it runs OCR across
    the whole uploaded image and returns the highest-confidence text result
    that looks plate-shaped (see _looks_like_plate). For best results, the
    uploaded photo should be reasonably cropped/zoomed to the plate already,
    which the UI's help text tells the admin. A dedicated plate-localization
    model (e.g. a small YOLO model trained on plates) would improve this on
    messier photos, but is a separate, larger piece of work than what was
    asked for here -- noting this as a known limitation, not hiding it.
"""
import re
import threading

from app.config import settings

_reader = None
_reader_lock = threading.Lock()


def _get_reader():
    """Lazily creates the single shared EasyOCR Reader instance. Loading
    EasyOCR's models takes a few seconds the first time -- this happens once
    per app run (on the first blacklist photo upload), not per request."""
    global _reader
    if _reader is None:
        with _reader_lock:
            if _reader is None:  # re-check inside the lock (double-checked locking)
                import easyocr
                _reader = easyocr.Reader(settings.OCR_LANGUAGES, gpu=settings.OCR_USE_GPU)
    return _reader


def _looks_like_plate(text: str) -> bool:
    """Heuristic filter: plate text is short, mostly alphanumeric, with no
    spaces-only or punctuation-only garbage. This doesn't validate against
    any specific country's plate FORMAT (formats vary too much across
    regions/vehicle classes to hardcode safely) -- it just filters out
    obviously-wrong OCR noise like a single stray character or a long
    sentence-like string that isn't plate-shaped at all."""
    cleaned = re.sub(r"[^A-Z0-9]", "", text.upper())
    return 4 <= len(cleaned) <= 12 and any(c.isdigit() for c in cleaned)


def extract_plate_text(image_path: str) -> dict:
    """Runs OCR on the given image file and returns the best plate-like
    text guess.

    Returns: {
        "text": str | None,        -- best guess, cleaned to A-Z0-9 only, or None if nothing plate-like found
        "confidence": float,        -- 0.0-1.0, EasyOCR's confidence for the chosen result
        "all_detections": [...]     -- every text fragment EasyOCR found, for the admin to inspect/manually pick from if the top guess is wrong
    }

    This never raises for "no text found" -- that's an expected, common
    outcome (blurry photo, plate not visible, glare), not an error. It only
    raises if the image file itself can't be read at all.
    """
    reader = _get_reader()
    raw_results = reader.readtext(image_path)  # [(bbox, text, confidence), ...]

    all_detections = [
        {"text": text, "confidence": round(float(conf), 3)}
        for (_bbox, text, conf) in raw_results
    ]

    plate_candidates = [
        d for d in all_detections if _looks_like_plate(d["text"])
    ]

    if not plate_candidates:
        return {"text": None, "confidence": 0.0, "all_detections": all_detections}

    best = max(plate_candidates, key=lambda d: d["confidence"])
    cleaned_text = re.sub(r"[^A-Z0-9]", "", best["text"].upper())

    return {
        "text": cleaned_text,
        "confidence": best["confidence"],
        "all_detections": all_detections,
    }