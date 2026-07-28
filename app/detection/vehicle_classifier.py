"""
Secondary vehicle classifier for Indian vehicle types.

COCO's object detection classes do not include "Auto Rickshaw", "Van", or
distinguish between "Car" and "Three Wheeler". This module provides a
rule-based classifier that uses bounding box geometry, COCO class output,
and contextual features to map raw YOLO detections into the project's
vehicle type categories:

    Car, Bike, Auto Rickshaw, Van, Truck, Bus, Heavy Vehicle

Key fixes in this version:
  - Large SUVs (Fortuner, Scorpio, Innova) were being classified as "Van"
    because they produce wider/taller boxes. Thresholds raised so only
    genuinely van-shaped boxes (aspect > 2.0) are called "Van".
  - Animals (dog, cat, cow, horse, sheep) share COCO class 0 with person.
    We filter them by aspect ratio + area: animals tend to be smaller and
    have a wide, low bounding box vs tall persons.

The classifier works by combining multiple signals:
  1. COCO class label (the primary signal)
  2. Bounding box aspect ratio (width/height)
  3. Bounding box area (relative to frame)
  4. Bounding box position in frame (vehicles near ground level vs elevated)
  5. Height-to-width characteristics typical of each vehicle type
"""
from app.config import settings


# COCO class id -> base label mapping (vehicle classes only)
COCO_LABELS = {
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

# COCO animal class IDs that sometimes get detected as "person" or confuse
# the pipeline. We explicitly mark these as non-person non-vehicle.
ANIMAL_COCO_CLASSES = {15, 16, 17, 18, 19, 20, 21, 22, 23}
# 15=cat, 16=dog, 17=horse, 18=sheep, 19=cow, 20=elephant,
# 21=bear, 22=zebra, 23=giraffe


def is_animal_class(coco_class_id: int) -> bool:
    """Returns True if the COCO class is an animal (not a vehicle or person)."""
    return coco_class_id in ANIMAL_COCO_CLASSES


def is_invalid_vehicle_geometry(box: tuple) -> bool:
    """Returns True if the bounding box geometry indicates a non-vehicle structure
    (e.g., pipes, poles, wall edges, cables, railings, or ground lines).

    Geometrical Rules for False Positives:
      1. Extreme Thin Vertical Strip: width < 12% of height (w/h < 0.12)
         e.g., vertical pipes, drain pipes, poles.
      2. Extreme Thin Horizontal Strip: height < 10% of width (h/w < 0.10)
         e.g., horizontal pipes, curb edges, wall lines.
      3. Impossibly Thin Bounding Box: min(width, height) < 14 pixels.
    """
    x1, y1, x2, y2 = box
    w = max(abs(x2 - x1), 1e-5)
    h = max(abs(y2 - y1), 1e-5)

    if min(w, h) < 14:
        return True

    aspect_wh = w / h
    aspect_hw = h / w

    # Vertical pipe/pole/wall edge check
    if aspect_wh < 0.12:
        return True

    # Horizontal pipe/curb line check
    if aspect_hw < 0.10:
        return True

    return False



def perspective_scale(y_bottom: float, frame_height: int,
                      horizon: float = None) -> float:
    """Apparent-size multiplier for an object whose box bottom sits at y_bottom.

    A fixed camera sees the same vehicle much smaller near the horizon than at
    the foreground. Judging "is this small enough to be an auto rickshaw?" on
    raw box area therefore mislabels every distant car as an auto -- which is
    exactly what the previous absolute thresholds did.

    Model: ground objects scale roughly linearly with how far below the horizon
    line they sit. Returns 1.0 at the bottom edge of the frame, falling toward
    PERSPECTIVE_MIN_SCALE at the horizon. Area scales with the SQUARE of this.

    This is an uncalibrated approximation -- correct rectification needs the
    camera's homography, which the operator does not supply. It is a large
    improvement on ignoring depth entirely, not a substitute for calibration.
    """
    if horizon is None:
        horizon = settings.PERSPECTIVE_HORIZON_Y

    y_norm = y_bottom / max(frame_height, 1)
    if y_norm <= horizon:
        return settings.PERSPECTIVE_MIN_SCALE

    scale = (y_norm - horizon) / max(1.0 - horizon, 1e-6)
    return max(settings.PERSPECTIVE_MIN_SCALE, min(1.0, scale))


def is_edge_truncated(box: tuple, frame_width: int, frame_height: int,
                      margin_frac: float = 0.01) -> bool:
    """True if the box is clipped by a frame edge, so only part of the vehicle
    is visible. A long vehicle entering frame shows a short stub of itself."""
    x1, y1, x2, y2 = box
    mx = frame_width * margin_frac
    my = frame_height * margin_frac
    return (x1 <= mx or y1 <= my
            or x2 >= frame_width - mx or y2 >= frame_height - my)


# What a COCO label means when we can only see part of the vehicle and the
# size/shape rules therefore cannot be trusted.
_TRUNCATED_FALLBACK = {
    "bicycle": "Bike",
    "motorcycle": "Bike",
    "car": "Car",
    "bus": "Bus",
    "truck": "Truck",
}


def classify_vehicle(coco_class_id: int, box: tuple, frame_width: int,
                     frame_height: int, truncated: bool = False) -> str:
    """Classify a detected vehicle into the project's vehicle type categories.

    Size-based rules run on a PERSPECTIVE-NORMALIZED area: the raw relative area
    divided by the square of the expected scale at that depth. The result
    approximates "how big would this look if it were in the foreground?", so one
    set of thresholds works across the whole frame.

    Args:
        coco_class_id: COCO class ID from YOLO detection
        box: (x1, y1, x2, y2) bounding box in pixel coordinates
        frame_width: width of the source frame in pixels
        frame_height: height of the source frame in pixels

    Returns:
        One of: "Car", "Bike", "Auto Rickshaw", "Van", "Truck", "Bus",
                "Heavy Vehicle"
    """
    coco_label = COCO_LABELS.get(coco_class_id)
    if coco_label is None:
        return "Car"

    # Every rule below reasons from the size and shape of a WHOLE vehicle. When
    # the box is a fragment -- a van cut by the focus-area boundary showing only
    # its driver cab -- those rules read the fragment as a small, squarish
    # vehicle and confidently answer "Auto Rickshaw". A three-wheeler label on a
    # van is worse than no refinement at all, so fall back to what the COCO
    # class alone implies.
    if truncated:
        return _TRUNCATED_FALLBACK.get(coco_label, "Car")

    x1, y1, x2, y2 = box
    w = x2 - x1
    h = y2 - y1
    area = w * h
    aspect = w / max(h, 1)

    # Normalize area relative to frame size for resolution-independent thresholds
    frame_area = frame_width * frame_height
    raw_relative_area = area / max(frame_area, 1)

    # ...then correct for depth, so the thresholds below mean the same thing
    # whether the vehicle is at the gate or at the far end of the lot.
    scale = perspective_scale(y2, frame_height)
    relative_area = raw_relative_area / (scale ** 2)

    # Depth correction on a distant object divides by a very small number, so
    # cap the result -- otherwise a far-off car explodes past the Heavy Vehicle
    # threshold purely from division noise.
    relative_area = min(relative_area, settings.PERSPECTIVE_MAX_NORMALIZED_AREA)

    # w/h used by the sub-classifiers must be depth-corrected too, since they
    # carry absolute pixel cutoffs (e.g. "max dimension < 200px").
    w = w / scale
    h = h / scale

    # --- Two-wheelers: bicycle and motorcycle ---
    if coco_label in ("bicycle", "motorcycle"):
        return "Bike"

    # --- Car class: could be Car, Auto Rickshaw, or Van ---
    if coco_label == "car":
        return _classify_car_like(aspect, relative_area, w, h)

    # --- Bus class: could be Bus or Auto Rickshaw (YOLO misclassification) ---
    if coco_label == "bus":
        return _classify_bus_like(aspect, relative_area, w, h)

    # --- Truck class: could be Truck, Heavy Vehicle, Van, or Auto Rickshaw ---
    if coco_label == "truck":
        return _classify_truck_like(aspect, relative_area, w, h)

    return "Car"


def _classify_car_like(aspect: float, relative_area: float,
                       w: float, h: float) -> str:
    """Subclassify a COCO 'car' detection.

    FIX: Large SUVs (Fortuner, Scorpio, Innova) were misclassified as Van
    because they have a wide wheelbase. The Van threshold is raised to
    aspect > 2.0 so only genuine panel vans / minibuses get that label.

    Auto Rickshaw:
      - Small bounding box (relative_area < 0.04)
      - Roughly square (0.5 < aspect < 1.5)
      - Max dimension < 200px (at full resolution)

    Van:
      - Genuinely very wide box (aspect > 2.0) — rules out all SUVs
      - OR very tall and narrow (side-on minivan view): aspect < 0.55
    """
    # Very small, roughly square -> Auto Rickshaw
    if relative_area < 0.04 and 0.5 < aspect < 1.5 and max(w, h) < 200:
        return "Auto Rickshaw"

    # Tall and very narrow (side-on minivan, not an SUV) -> Van
    if aspect < 0.55 and relative_area > 0.02:
        return "Van"

    # Very wide (genuine sliding-door van / minibus) -> Van
    # Threshold raised from 1.8 to 2.0 to protect SUVs
    if aspect > 2.0 and relative_area > 0.04:
        return "Van"

    # Everything else that YOLO calls "car" is a Car (incl. SUVs, sedans, hatchbacks)
    return "Car"


def _classify_bus_like(aspect: float, relative_area: float,
                       w: float, h: float) -> str:
    """Subclassify a COCO 'bus' detection.

    Auto rickshaws are frequently misclassified as 'bus' because of their
    boxy, enclosed shape with a roof. The key differentiator is size: auto
    rickshaws are dramatically smaller than actual buses.
    """
    # Small 'bus' detection -> almost certainly an Auto Rickshaw
    if relative_area < 0.05:
        return "Auto Rickshaw"

    # Medium-small 'bus' with square-ish aspect -> likely Auto Rickshaw
    if relative_area < 0.08 and 0.5 < aspect < 1.6:
        return "Auto Rickshaw"

    # Actual bus: large, typically wide
    return "Bus"


def _classify_truck_like(aspect: float, relative_area: float,
                         w: float, h: float) -> str:
    """Subclassify a COCO 'truck' detection.

    Auto rickshaws can be misclassified as 'truck' (especially cargo
    three-wheelers with a flat rear). Size is again the primary
    differentiator.
    """
    # Small 'truck' detection -> Auto Rickshaw
    if relative_area < 0.04:
        return "Auto Rickshaw"

    # Medium-small, compact shape -> Auto Rickshaw or Van
    if relative_area < 0.06 and 0.6 < aspect < 1.5:
        if max(w, h) < 180:
            return "Auto Rickshaw"
        return "Van"

    # Very large truck -> Heavy Vehicle
    if relative_area > 0.15:
        return "Heavy Vehicle"

    # Large with wide aspect -> Heavy Vehicle
    if relative_area > 0.10 and aspect > 1.5:
        return "Heavy Vehicle"

    return "Truck"


def is_likely_animal_person(box: tuple, frame_width: int, frame_height: int) -> bool:
    """
    Returns True if a COCO 'person' detection is likely an animal (dog, cow,
    etc.) rather than an actual human. Animals tend to be:
      - Low to the ground (wide, short bounding box — aspect > 1.4)
      - Small relative to the frame area (< 1%)
    """
    x1, y1, x2, y2 = box
    w = x2 - x1
    h = y2 - y1
    if h <= 0:
        return False
    aspect = w / h
    relative_area = (w * h) / max(frame_width * frame_height, 1)

    # Animals are wide & short (dog, cow) while people are tall & narrow
    if aspect > 1.4 and relative_area < 0.015:
        return True

    # Very tiny detection — more likely a bird/animal than a person
    if relative_area < 0.003:
        return True

    return False


# Wheel-count grouping for reporting. The detector's fine-grained type is the
# source of truth; this is a view over it.
VEHICLE_GROUPS = {
    "Bike":          "two_wheeler",
    "Auto Rickshaw": "three_wheeler",
    "Car":           "four_wheeler",
    "Van":           "four_wheeler",
    "Truck":         "heavy_vehicle",
    "Bus":           "heavy_vehicle",
    "Heavy Vehicle": "heavy_vehicle",
}

GROUP_LABELS = {
    "two_wheeler":   "Two Wheeler",
    "three_wheeler": "Three Wheeler",
    "four_wheeler":  "Four Wheeler",
    "heavy_vehicle": "Heavy Vehicle",
}


def vehicle_group(vehicle_type: str) -> str:
    """Map a fine-grained type to its wheel-count group (two/three/four/heavy)."""
    return VEHICLE_GROUPS.get(vehicle_type, "four_wheeler")


def get_vehicle_color(vehicle_type: str) -> tuple:
    """Returns BGR color for overlay drawing for each vehicle type."""
    colors = {
        "Car": (0, 220, 0),
        "Bike": (255, 191, 0),
        "Auto Rickshaw": (0, 200, 255),
        "Van": (255, 165, 0),
        "Truck": (0, 120, 255),
        "Bus": (255, 0, 180),
        "Heavy Vehicle": (0, 0, 255),
        "Person": (200, 200, 200),
    }
    return colors.get(vehicle_type, (180, 180, 180))
