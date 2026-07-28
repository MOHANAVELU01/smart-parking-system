"""
Number Plate OCR Reader.

Uses EasyOCR to extract licence plate text from vehicle bounding box crops.

WHY THIS IS NOT JUST "OCR THE BOTTOM OF THE BOX"
------------------------------------------------
The earlier version cropped the bottom 45% of the vehicle box, OCR'd all of it,
and -- when the plate pattern did not match -- returned the LONGEST piece of
text it happened to see. On a bus that region contains the operator name, the
manufacturer badge and the destination board, so a bus with plate TN13AP0689
returned "ANBJR": a garbled read of the body lettering, confidently stored as
the vehicle's registration.

Returning a wrong plate is worse than returning nothing, because the plate is
matched against the blacklist. A junk read can raise a blacklist alert against
an innocent vehicle, or mask a real one. So this module now:

  1. LOCALISES the plate before reading it. Indian plates are high-contrast
     rectangles with a known colour (yellow = commercial, white = private) and
     a wide aspect ratio. We find those regions and OCR only them, instead of
     handing the model an entire bus rear covered in text.
  2. VALIDATES strictly against the Indian plate format. Anything that does not
     match is discarded and we report "no plate yet" -- there is no fallback to
     arbitrary text.
  3. CORRECTS the character confusions OCR reliably makes (O/0, I/1, S/5, B/8)
     using each character's position, since we know which slots hold letters
     and which hold digits.
  4. VOTES across frames. A plate is only accepted once the same value has been
     read on separate frames, so a single bad read cannot stick.
"""
import re
import threading
import time
import logging
import cv2
import numpy as np
from concurrent.futures import ThreadPoolExecutor

logger = logging.getLogger("plate_reader")

# Indian registration: state (2 alpha) + district (1-2 digit)
#                    + series (1-3 alpha) + number (4 digit)
# e.g. TN13AP0689 -> TN | 13 | AP | 0689
_PLATE_RE = re.compile(r'^[A-Z]{2}\d{1,2}[A-Z]{1,3}\d{4}$')

# OCR confusions, resolved by position: we know which slots must be letters and
# which must be digits, so the ambiguity is decidable.
_TO_DIGIT = {'O': '0', 'Q': '0', 'D': '0', 'I': '1', 'L': '1', 'J': '1',
             'S': '5', 'B': '8', 'Z': '2', 'G': '6', 'T': '7', 'A': '4'}
_TO_ALPHA = {'0': 'O', '1': 'I', '5': 'S', '8': 'B', '2': 'Z', '6': 'G',
             '4': 'A', '7': 'T'}

# Most corrections we will make before deciding the string was never a plate.
_MAX_EDITS = 3

# Real RTO state/UT codes. A closed set, so it cheaply rejects strings that
# merely happen to fit the shape (body text, destination boards, ad copy).
_STATE_CODES = {
    'AN', 'AP', 'AR', 'AS', 'BR', 'CG', 'CH', 'DD', 'DL', 'DN', 'GA', 'GJ',
    'HP', 'HR', 'JH', 'JK', 'KA', 'KL', 'LA', 'LD', 'MH', 'ML', 'MN', 'MP',
    'MZ', 'NL', 'OD', 'OR', 'PB', 'PY', 'RJ', 'SK', 'TG', 'TN', 'TR', 'TS',
    'UK', 'UA', 'UP', 'WB', 'BH',
}

# Cache: track_id -> (plate_str, timestamp)
_cache: dict[int, tuple[str, float]] = {}
_CACHE_TTL = 30.0  # seconds before re-reading a CONFIRMED plate
_RETRY_INTERVAL = 0.4  # min seconds between OCR attempts on an unread track
_cache_lock = threading.Lock()

# track_id -> list of recent validated candidate reads, for cross-frame voting.
_votes: dict[int, list[str]] = {}
_VOTES_NEEDED = 2      # same plate on this many frames before we believe it
_MAX_VOTES = 6

# Thread pool — 2 workers keeps CPU impact low on CPU-only deployments
_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="ocr")
_reader = None          # lazy-loaded EasyOCR Reader
_reader_lock = threading.Lock()
_ocr_available = False


def _get_reader():
    """Lazy-load EasyOCR reader (first call takes 2–5 s to init)."""
    global _reader, _ocr_available
    with _reader_lock:
        if _reader is not None:
            return _reader
        try:
            import easyocr
            from app.config import settings
            # gpu was hardcoded False, so plate OCR competed with detection for
            # CPU time even on a machine whose tier had already decided the GPU
            # should handle it (settings.OCR_USE_GPU, see config/hardware.py).
            use_gpu = settings.OCR_USE_GPU
            _reader = easyocr.Reader(settings.OCR_LANGUAGES, gpu=use_gpu, verbose=False)
            _ocr_available = True
            logger.info("EasyOCR plate reader initialised (%s mode)",
                        "GPU" if use_gpu else "CPU")
        except ImportError:
            logger.warning("EasyOCR not installed — plate reading disabled")
            _reader = False          # sentinel: don't retry
        except Exception as e:
            logger.warning("EasyOCR init failed: %s", e)
            _reader = False
        return _reader


# --------------------------------------------------------------------------- #
# PLATE LOCALISATION                                                           #
# --------------------------------------------------------------------------- #
def find_plate_regions(crop: np.ndarray, max_candidates: int = 4) -> list:
    """Locate likely plate rectangles inside a vehicle crop.

    Indian plates are a strong visual target: a saturated yellow (commercial)
    or bright white (private) rectangle, far wider than it is tall. Isolating
    them by colour keeps the OCR away from body text, which is what produced
    "ANBJR" from a bus whose plate actually read TN13AP0689.

    Returns [(x, y, w, h), ...] in crop coordinates, best candidate first.
    """
    if crop is None or crop.size == 0:
        return []

    ch, cw = crop.shape[:2]
    if ch < 8 or cw < 20:
        return []

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

    # Yellow commercial plates: strong hue around 15-40 with real saturation.
    # Kept as its OWN mask. Combining it with a white mask is what broke this
    # first: a white bus body is itself "white", so the union closed into one
    # blob covering the whole vehicle with the plate buried inside it.
    yellow = cv2.inRange(hsv, np.array([15, 70, 70]), np.array([40, 255, 255]))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 5))
    yellow_closed = cv2.morphologyEx(yellow, cv2.MORPH_CLOSE, kernel)

    # White plates cannot be found by colour on a white vehicle, so find them by
    # TEXT DENSITY instead: blackhat exposes dark glyphs on a light background,
    # and a horizontal gradient makes character edges into a solid bar.
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    grad = cv2.Sobel(blackhat, cv2.CV_32F, 1, 0, ksize=3)
    grad = np.absolute(grad)
    gmin, gmax = float(grad.min()), float(grad.max())
    if gmax > gmin:
        grad = (255 * (grad - gmin) / (gmax - gmin)).astype(np.uint8)
    else:
        grad = np.zeros_like(gray)
    grad = cv2.GaussianBlur(grad, (5, 5), 0)
    grad = cv2.morphologyEx(grad, cv2.MORPH_CLOSE, kernel)
    _t, text_mask = cv2.threshold(grad, 0, 255,
                                  cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    text_mask = cv2.morphologyEx(text_mask, cv2.MORPH_CLOSE, kernel)

    scored = []
    for source, mask in (("yellow", yellow_closed), ("text", text_mask)):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            x, y, w, h = cv2.boundingRect(c)
            if h < 8 or w < 24:
                continue
            aspect = w / float(h)
            # Single-row Indian plates sit near 4.5:1; allow a wide band for
            # angle and for two-row plates (which are squarer).
            if not (1.5 <= aspect <= 7.0):
                continue
            area_frac = (w * h) / float(cw * ch)
            # Ignore specks and anything covering most of the vehicle (that is
            # the body panel, not a plate).
            if area_frac < 0.002 or area_frac > 0.35:
                continue

            # Prefer plate-like aspect, actual yellow pixels, and lower
            # placement -- plates sit low, badges and destination boards high.
            aspect_score = 1.0 - min(abs(aspect - 4.5) / 4.5, 1.0)
            yellow_frac = (float(np.count_nonzero(yellow[y:y + h, x:x + w]))
                           / max(w * h, 1))
            depth_score = (y + h / 2.0) / float(ch)
            score = aspect_score * 2.0 + yellow_frac * 2.0 + depth_score
            if source == "yellow":
                score += 0.5        # a yellow rectangle is a strong prior

            scored.append((score, (x, y, w, h)))

    # Drop near-duplicates found by both passes, keeping the better-scored one.
    scored.sort(key=lambda s: -s[0])
    kept: list = []
    for score, rect in scored:
        x, y, w, h = rect
        if any(abs(x - kx) < kw * 0.5 and abs(y - ky) < max(kh, 1) * 0.8
               for (kx, ky, kw, kh) in kept):
            continue
        kept.append(rect)
        if len(kept) >= max_candidates:
            break
    return kept


def _preprocess_crop(crop: np.ndarray) -> np.ndarray:
    """Upscale and binarize a plate crop to improve OCR accuracy."""
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    h, w = gray.shape
    # Plate crops are small once localised, so upscale harder than before --
    # EasyOCR needs roughly 32px of character height to be reliable.
    if h < 48 and h > 0:
        scale = max(2, int(np.ceil(48 / h)))
        gray = cv2.resize(gray, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC)
    gray = cv2.bilateralFilter(gray, 7, 50, 50)     # denoise, keep edges sharp
    _th, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary


# --------------------------------------------------------------------------- #
# VALIDATION                                                                   #
# --------------------------------------------------------------------------- #
def normalise_plate(raw: str) -> str:
    """Coerce an OCR string into a valid Indian plate, or return "".

    Position tells us what each character must be, so the classic OCR
    confusions are resolvable: a letter slot reading "0" is really "O", a digit
    slot reading "I" is really "1".

    Coercion alone is NOT enough to decide validity, though. Because every slot
    can be rewritten, almost any 9-11 character string can be bent into
    something matching the plate pattern -- the bus lettering "ANBJR0689"
    happily became "AN81R0689". So a candidate must also look like it was
    already a plate before correction:

      - the district group must contain a real digit,
      - the series group must contain a real letter,
      - the state code must be a real RTO code,
      - and the whole thing must need only a couple of corrections.

    Anything else is rejected rather than guessed at.
    """
    if not raw:
        return ""
    t = re.sub(r'[^A-Z0-9]', '', raw.upper())
    if not (9 <= len(t) <= 11):
        return ""

    head, tail, mid = t[:2], t[-4:], t[2:-4]
    if len(mid) < 2:                 # need >=1 district digit + >=1 series letter
        return ""

    # District digits run until the series letters start. With ambiguous glyphs
    # the split is not obvious, so try both 2- and 1-digit districts.
    for split in (2, 1):
        if len(mid) - split < 1:
            continue
        district_raw, series_raw = mid[:split], mid[split:]

        # Corrections are only credible on top of something already plate-shaped.
        if not any(c.isdigit() for c in district_raw):
            continue
        if not any(c.isalpha() for c in series_raw):
            continue
        if sum(1 for c in tail if c.isdigit()) < 2:
            continue

        state = ''.join(_TO_ALPHA.get(c, c) for c in head)
        if state not in _STATE_CODES:
            continue

        cand = (state
                + ''.join(_TO_DIGIT.get(c, c) for c in district_raw)
                + ''.join(_TO_ALPHA.get(c, c) for c in series_raw)
                + ''.join(_TO_DIGIT.get(c, c) for c in tail))

        if len(cand) != len(t):
            continue
        edits = sum(1 for a, b in zip(cand, t) if a != b)
        if edits > _MAX_EDITS:
            continue

        if _PLATE_RE.match(cand):
            return cand
    return ""


def _extract_plate_text(raw_results: list) -> str:
    """Pick a VALID plate out of OCR output, or return "" if there is none.

    Deliberately has no "longest token" fallback. That fallback is what let bus
    body lettering be stored as a registration number.
    """
    if not raw_results:
        return ""

    texts = [r[1] for r in raw_results]

    # Whole-string first: OCR often splits a plate across boxes ("TN13", "AP0689").
    joined = "".join(re.sub(r'[^A-Za-z0-9]', '', t) for t in texts)
    plate = normalise_plate(joined)
    if plate:
        return plate

    # Then each fragment on its own, in case the join pulled in neighbouring text.
    for t in texts:
        plate = normalise_plate(t)
        if plate:
            return plate

    # Finally adjacent pairs, for a plate split across exactly two boxes.
    for i in range(len(texts) - 1):
        plate = normalise_plate(texts[i] + texts[i + 1])
        if plate:
            return plate

    return ""


def _run_ocr_on_crop(crop: np.ndarray) -> str:
    """Blocking OCR — call only from thread pool. Returns "" if no valid plate."""
    reader = _get_reader()
    if not reader:
        return ""
    try:
        # Localisation is an OPTIMISATION, not a gate. It puts the real plate
        # first (and on a white-on-white vehicle it can miss entirely), but the
        # whole crop is always tried last so a localisation miss cannot cost us
        # the read. Safe to do because validation is strict: body lettering
        # picked up from the full crop is rejected, not guessed at.
        regions = list(find_plate_regions(crop))
        regions.append((0, 0, crop.shape[1], crop.shape[0]))

        for (x, y, w, h) in regions:
            pad_x, pad_y = int(w * 0.06) + 2, int(h * 0.25) + 2
            x1 = max(0, x - pad_x)
            y1 = max(0, y - pad_y)
            x2 = min(crop.shape[1], x + w + pad_x)
            y2 = min(crop.shape[0], y + h + pad_y)
            sub = crop[y1:y2, x1:x2]
            if sub.size == 0:
                continue
            results = reader.readtext(_preprocess_crop(sub), detail=1, paragraph=False)
            plate = _extract_plate_text(results)
            if plate:
                return plate
        return ""
    except Exception as e:
        logger.debug("OCR error: %s", e)
        return ""


def _record_vote(track_id: int, plate: str) -> str:
    """Return the plate once it has been read consistently, else "".

    Guards against a one-off misread becoming permanent: the pipeline stops
    re-reading a track as soon as plate_number is set, so whatever lands first
    would otherwise stick for the life of the track.
    """
    with _cache_lock:
        votes = _votes.setdefault(track_id, [])
        votes.append(plate)
        if len(votes) > _MAX_VOTES:
            del votes[:-_MAX_VOTES]
        if votes.count(plate) >= _VOTES_NEEDED:
            _votes.pop(track_id, None)
            return plate
    return ""


def read_plate_async(track_id: int, frame: np.ndarray,
                     box: tuple, callback) -> None:
    """
    Submit an async OCR job. `callback(track_id, plate_str)` is called
    from the thread pool ONLY when a validated plate is confirmed.

    Args:
        track_id: The ByteTrack persistent ID for caching.
        frame:    The full camera frame (BGR numpy array).
        box:      (x1, y1, x2, y2) bounding box in pixel coords.
        callback: Callable(track_id: int, plate: str) called on confirmation.
    """
    with _cache_lock:
        if track_id in _cache:
            cached_plate, cached_ts = _cache[track_id]
            if time.time() - cached_ts < _CACHE_TTL and cached_plate:
                callback(track_id, cached_plate)
                return
            # An empty cached result means "tried, found nothing". Retry, but
            # not every frame: reading plates on moving vehicles means the
            # pipeline calls this for the SAME track many times a second, and
            # OCR is CPU-heavy enough that submitting a job each time steals
            # time from detection and makes the video stutter. Throttle to one
            # attempt per _RETRY_INTERVAL, which still gives a vehicle several
            # tries during the seconds it is in view.
            if not cached_plate and time.time() - cached_ts < _RETRY_INTERVAL:
                return
    # Reserve this slot immediately so concurrent frames for the same track do
    # not all pass the throttle before the job below records its attempt.
    with _cache_lock:
        _cache[track_id] = ("", time.time())

    x1, y1, x2, y2 = map(int, box)
    h, w = frame.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return

    # Search the lower 60% of the vehicle. Localisation narrows it from there;
    # this bound just avoids windscreens and roof boards.
    vehicle_h = y2 - y1
    plate_y1 = y1 + int(vehicle_h * 0.40)
    crop = frame[plate_y1:y2, x1:x2].copy()
    if crop.size == 0:
        return

    def _job():
        plate = _run_ocr_on_crop(crop)
        if not plate:
            with _cache_lock:
                _cache[track_id] = ("", time.time())
            return

        confirmed = _record_vote(track_id, plate)
        if not confirmed:
            return          # seen once; wait for corroboration

        with _cache_lock:
            _cache[track_id] = (confirmed, time.time())
        try:
            callback(track_id, confirmed)
        except Exception:
            logger.exception("Plate callback failed for track %s", track_id)

    _executor.submit(_job)


def forget_track(track_id: int) -> None:
    """Drop cached state for a track that has left the scene."""
    with _cache_lock:
        _cache.pop(track_id, None)
        _votes.pop(track_id, None)


def is_available() -> bool:
    """Returns True if EasyOCR is installed and the reader can be loaded."""
    return _get_reader() is not False and _get_reader() is not None
