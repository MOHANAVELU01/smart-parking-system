"""
Vehicle detection + tracking + type classification.

Each camera gets its OWN YOLO model instance (not a shared one). This is
required because Ultralytics' tracking implementation keeps track state
INSIDE the model object. Calling model.track() from multiple threads on one
shared model corrupts each camera's track IDs.

Dense-camera tiled inference:
  For cameras covering dense parking lots (40+ bikes), a 2×2 overlapping
  tile strategy runs inference on 4 sub-tiles of the frame and merges the
  results with NMS. This effectively quadruples the resolution for small
  distant objects without requiring a larger model.

Classification mapping:
    COCO class      -> Project category
    bicycle (1)     -> Bike
    motorcycle (3)  -> Bike
    car (2)         -> Car / Auto Rickshaw / Van (via secondary classifier)
    bus (5)         -> Bus / Auto Rickshaw (via secondary classifier)
    truck (7)       -> Truck / Heavy Vehicle / Auto Rickshaw / Van (via secondary classifier)
"""
import threading
import torch
from ultralytics import YOLO, FastSAM
import numpy as np
import cv2
from app.config import settings
from app.detection.mask_manager import mask_manager
from app.detection.vehicle_classifier import (
    classify_vehicle, COCO_LABELS, is_edge_truncated, vehicle_group,
    is_likely_animal_person, is_invalid_vehicle_geometry, ANIMAL_COCO_CLASSES
)

# Detection + tracking together need both vehicle classes and the person
# class (for the "pushed scooter" case), so we ask YOLO for both and filter
# by purpose afterward rather than running two separate inference passes.
ALL_TRACKED_CLASSES = list(settings.VEHICLE_COCO_CLASSES) + [settings.PERSON_COCO_CLASS]


class Detection:
    """A single tracked object for one frame. track_id is the persistent ID
    assigned by ByteTrack/BoT-SORT -- None only in the rare case a detection
    exists but hasn't been assigned a track yet (first frame it appears)."""

    __slots__ = ("box", "confidence", "vehicle_type", "center", "track_id",
                 "is_person", "coco_class_id")

    def __init__(self, box, confidence, vehicle_type, track_id,
                 is_person=False, coco_class_id=None):
        self.box = box  # (x1, y1, x2, y2) in original frame coords
        self.confidence = confidence
        self.vehicle_type = vehicle_type
        self.track_id = track_id
        self.is_person = is_person
        self.coco_class_id = coco_class_id
        x1, y1, x2, y2 = box
        self.center = ((x1 + x2) / 2, (y1 + y2) / 2)


# A smaller box counts as "inside" a larger one at this much coverage.
_CONTAINMENT_MIN = 0.75

# To count as a member of a "group box", a detection must be this much smaller
# than the box wrapping it. Stops a big foreground vehicle that merely overlaps
# two smaller ones behind it from being mistaken for a group.
_GROUP_MEMBER_MAX_RATIO = 0.5

# (size ratio no longer used for ghost resolution -- see vehicle_group check)


def _is_person_det(d) -> bool:
    return getattr(d, "is_person", False) or getattr(d, "vehicle_type", "") == "Person"


def _precision_kwargs() -> dict:
    """Pass half= only when it will actually be used.

    Ultralytics warns "'half' is deprecated" whenever the argument is PRESENT,
    regardless of its value. Passing half=False on every inference call
    therefore emitted the warning several times per second and buried the real
    log messages -- camera errors and alerts -- under thousands of lines.

    FP16 is meaningless on CPU anyway (USE_HALF is False on every cpu_* tier),
    so on CPU the argument is simply omitted.
    """
    return {"half": True} if settings.USE_HALF else {}


def _box_area(b) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _containment(inner, outer) -> float:
    """Fraction of `inner` that lies inside `outer` (0.0-1.0).

    IoU cannot express this: a small box fully inside a large one has low IoU
    but is completely contained, which is exactly the case we need to catch.
    """
    ix1, iy1 = max(inner[0], outer[0]), max(inner[1], outer[1])
    ix2, iy2 = min(inner[2], outer[2]), min(inner[3], outer[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    a = _box_area(inner)
    return inter / a if a > 0 else 0.0


def _suppress_container_boxes(dets: list) -> list:
    """Remove redundant sub-boxes, partial fragments, group boxes, and false inner detections.

    Solves:
      1. Spurious Sub-Detection on Vehicle Body (e.g. ID 6 Bike inside a Car/Truck):
         If a tiny detection B (area < 18% of outer vehicle A) is >75% contained inside
         a large 4-wheeler/heavy vehicle A, B is a false detection on the vehicle body
         (mirror, door handle, emblem) unless B is a human Person. Drop B!

      2. Partial Vehicle Fragment Boxes (e.g. front-end box vs full vehicle box):
         If box B is >65% contained inside outer box A, and both belong to the same vehicle
         family (four_wheeler vs four_wheeler, or heavy_vehicle vs heavy_vehicle), B is a
         partial fragment of vehicle A. Drop B!

      3. Group Box Wrapping Multiple Vehicles:
         If box A wraps 2 or more smaller vehicle detections (much_smaller), box A is a
         group box and is dropped.

      4. Cross-Class Duplicate Detections of Same Vehicle:
         If two boxes cover the same vehicle under slightly different class labels (e.g.
         Car vs Van vs Truck), drop the lower-confidence detection.
    """
    if len(dets) < 2:
        return dets

    n = len(dets)
    boxes = [d.box for d in dets]
    areas = [_box_area(b) for b in boxes]

    swallowed: dict[int, list[int]] = {}
    for i in range(n):
        inner = []
        for j in range(n):
            if i == j or areas[j] >= areas[i] or areas[j] <= 0:
                continue
            if _containment(boxes[j], boxes[i]) >= 0.65:
                inner.append(j)
        swallowed[i] = inner

    drop = set()
    for i, inner in swallowed.items():
        if i in drop or not inner:
            continue

        # 1. Check for group box (wrapping 2+ smaller vehicles)
        much_smaller = [j for j in inner if areas[j] < areas[i] * _GROUP_MEMBER_MAX_RATIO]
        if len(much_smaller) >= 2:
            drop.add(i)
            continue

        for j in inner:
            if j in drop:
                continue

            # A human standing beside/in front of a vehicle is NOT a duplicate
            if _is_person_det(dets[j]):
                continue

            # 2. Spurious sub-detection on vehicle body (e.g. 30px "Bike" on door handle inside Car)
            if areas[j] < areas[i] * 0.18 and _containment(boxes[j], boxes[i]) >= 0.75:
                drop.add(j)
                continue

            # 3. Partial vehicle fragments or same family duplicates (e.g. front-half Car vs full Car)
            grp_i = vehicle_group(dets[i].vehicle_type)
            grp_j = vehicle_group(dets[j].vehicle_type)
            if grp_i == grp_j and grp_i in ("four_wheeler", "heavy_vehicle"):
                drop.add(j if areas[j] < areas[i] else i)
                continue

            if grp_i == grp_j and dets[i].vehicle_type == dets[j].vehicle_type:
                # Same vehicle type, high containment -> drop smaller/fragment box
                drop.add(j if areas[j] < areas[i] else i)
                continue

    return [d for k, d in enumerate(dets) if k not in drop]


def _nms_merge(all_boxes: list[tuple], iou_threshold: float = None) -> list[int]:
    """Pure-Python NMS used to merge detections from overlapping tiles.
    Returns indices of boxes to KEEP.
    """
    if not all_boxes:
        return []
    boxes = np.array([[b[0], b[1], b[2], b[3]] for b in all_boxes], dtype=np.float32)
    scores = np.array([b[4] for b in all_boxes], dtype=np.float32)
    classes = np.array([b[5] if len(b) > 5 else 0 for b in all_boxes])
    if iou_threshold is None:
        iou_threshold = settings.NMS_IOU_THRESHOLD

    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        iou = inter / (areas[i] + areas[rest] - inter + 1e-6)

        # High containment of smaller box inside larger box -> suppress fragment
        containment = inter / (np.minimum(areas[i], areas[rest]) + 1e-6)

        suppress = (classes[rest] == classes[i]) & ((iou > iou_threshold) | (containment > 0.65))
        order = rest[~suppress]
    return keep


class VehicleDetector:
    """One instance per camera. Wraps a single YOLO model with tracking
    enabled, and classifies each tracked box into the project's vehicle-type
    categories using the secondary classifier."""

    def __init__(self, cam_id: str):
        self.cam_id = cam_id
        self._is_dense = cam_id in settings.DENSE_CAM_IDS

        # Set by the pipeline when it crops the frame to the focus area, so the
        # focus-straddle test knows these coordinates are crop-relative.
        self.roi_cropped = False

        # Assigns stable IDs to merged tile detections on the dense path. Kept
        # per-detector because each camera tracks independently.
        from app.tracking.iou_tracker import IouTracker
        import yaml as _yaml
        _buf, _iou = 15, 0.3
        try:
            _cfg = _yaml.safe_load(open(settings.TRACKER_CONFIG))
            _buf = int(_cfg.get("track_buffer", 15))
            # Looser than the ByteTrack match_thresh: axis-aligned boxes of the
            # same vehicle across frames overlap less than their oriented boxes.
            _iou = 0.3
        except Exception:
            pass
        self._iou_tracker = IouTracker(iou_threshold=_iou, max_age=_buf, min_hits=1)
        self.model = YOLO(settings.MODEL_PATH)
        self.model.to(settings.DEVICE)
        # FP16 halves memory traffic on CUDA tensor cores; CPU has no FP16 path
        # worth using, so the tier only enables this on GPU.
        if settings.USE_HALF:
            self.model.model.half()
        # FastSAM gives pixel-accurate mask centroids, but costs a second
        # forward pass per detection — only the top GPU tier can afford it.
        if settings.USE_FASTSAM:
            self.fastsam = FastSAM(settings.FASTSAM_PATH)
            self.fastsam.to(settings.DEVICE)
            self._use_fastsam = True
        else:
            self.fastsam = None
            self._use_fastsam = False
        self._inference_lock = threading.Lock()

        # Per-camera confidence / resolution settings
        if self._is_dense:
            self._conf = settings.DENSE_CONFIDENCE
            self._imgsz = settings.DENSE_INPUT_WIDTH
        else:
            self._conf = settings.CONFIDENCE_THRESHOLD
            self._imgsz = settings.DETECTION_INPUT_WIDTH

    # ------------------------------------------------------------------
    # PUBLIC INTERFACE
    # ------------------------------------------------------------------
    def detect_and_track(self, frame) -> list[Detection]:
        """Runs YOLO detection + tracking. For dense cameras, uses 2×2
        tiled inference to catch small/distant vehicles. Returns Detection
        objects in ORIGINAL frame coordinates."""
        if self._is_dense:
            return self._detect_tiled(frame)
        return self._detect_single(frame)

    # ------------------------------------------------------------------
    # SINGLE-FRAME INFERENCE (standard cameras)
    # ------------------------------------------------------------------
    def _detect_single(self, frame) -> list[Detection]:
        h_frame, w_frame = frame.shape[:2]

        # Pre-resize for speed (INTER_NEAREST is fastest mode)
        target_w = self._imgsz
        if w_frame > target_w:
            scale = target_w / w_frame
            resized_h = int(h_frame * scale)
            infer_frame = cv2.resize(frame, (target_w, resized_h),
                                     interpolation=cv2.INTER_NEAREST)
        else:
            infer_frame = frame
            scale = 1.0

        with self._inference_lock:
            with torch.no_grad():
                results = self.model.track(
                    infer_frame,
                    imgsz=self._imgsz,
                    conf=self._conf,
                    iou=settings.NMS_IOU_THRESHOLD,
                    max_det=settings.MAX_DETECTIONS,
                    agnostic_nms=settings.AGNOSTIC_NMS,
                    classes=ALL_TRACKED_CLASSES,
                    device=settings.DEVICE,
                    **_precision_kwargs(),
                    tracker=settings.TRACKER_CONFIG,
                    persist=True,
                    verbose=False
                )

        return self._parse_results(results, frame, scale, w_frame, h_frame)

    # ------------------------------------------------------------------
    # TILED INFERENCE (dense cameras — 2×2 overlapping tiles)
    # ------------------------------------------------------------------
    def _detect_tiled(self, frame) -> list[Detection]:
        """Split the frame into 4 overlapping tiles (50% overlap), run
        standard inference on each tile, then merge with NMS.

        Using persist=False for tiled inference because ByteTrack track IDs
        are assigned on the merged result set (below), not per-tile.
        """
        h, w = frame.shape[:2]
        # Tile boundaries: top-left, top-right, bottom-left, bottom-right
        # 60% overlap means tiles extend 60% of half-frame past their corner
        half_w, half_h = w // 2, h // 2
        overlap_w = int(half_w * 0.3)   # 30% horizontal overlap
        overlap_h = int(half_h * 0.3)   # 30% vertical overlap

        tiles = [
            (0,             0,             half_w + overlap_w,   half_h + overlap_h),   # TL
            (half_w - overlap_w, 0,        w,                    half_h + overlap_h),   # TR
            (0,             half_h - overlap_h, half_w + overlap_w,   h),               # BL
            (half_w - overlap_w, half_h - overlap_h, w,          h),                    # BR
        ]

        raw_boxes = []   # (x1, y1, x2, y2, conf, cls_id) in FULL FRAME coords

        for (tx1, ty1, tx2, ty2) in tiles:
            tile = frame[ty1:ty2, tx1:tx2]
            t_h, t_w = tile.shape[:2]

            # Scale tile to inference width
            scale = self._imgsz / t_w if t_w > self._imgsz else 1.0
            if scale != 1.0:
                t_h2 = int(t_h * scale)
                tile_resized = cv2.resize(tile, (self._imgsz, t_h2),
                                          interpolation=cv2.INTER_LINEAR)
            else:
                tile_resized = tile

            with torch.no_grad():
                # Use model() without tracking for tile inference (track on merged)
                res = self.model(
                    tile_resized,
                    imgsz=self._imgsz,
                    conf=self._conf,
                    iou=settings.NMS_IOU_THRESHOLD,
                    max_det=settings.MAX_DETECTIONS,
                    agnostic_nms=settings.AGNOSTIC_NMS,
                    classes=ALL_TRACKED_CLASSES,
                    device=settings.DEVICE,
                    **_precision_kwargs(),
                    verbose=False
                )
            if not res or res[0].boxes is None:
                continue

            boxes_r = res[0].boxes
            for i in range(len(boxes_r)):
                cls_id = int(boxes_r.cls[i])
                conf   = float(boxes_r.conf[i])
                bx1, by1, bx2, by2 = map(float, boxes_r.xyxy[i].cpu().numpy())
                # Rescale from tile inference resolution → tile pixel coords
                inv_scale = 1.0 / scale
                bx1, bx2 = bx1 * inv_scale, bx2 * inv_scale
                by1, by2 = by1 * inv_scale, by2 * inv_scale
                # Offset to full frame coords
                fx1 = bx1 + tx1
                fy1 = by1 + ty1
                fx2 = bx2 + tx1
                fy2 = by2 + ty1
                raw_boxes.append((fx1, fy1, fx2, fy2, conf, cls_id))

        if not raw_boxes:
            return []

        # Merge duplicate detections from adjacent tiles. Same bike seen in two
        # overlapping tiles has very high IoU (~0.8+); two DIFFERENT bikes
        # parked close have far less, so a higher threshold here keeps closely
        # packed vehicles as separate boxes instead of collapsing them into one.
        keep_idxs = _nms_merge(raw_boxes, iou_threshold=settings.NMS_IOU_THRESHOLD)
        merged = [raw_boxes[i] for i in keep_idxs]

        # Assign stable track IDs to the MERGED tile detections directly.
        #
        # The previous code discarded `merged` and re-ran a full-frame
        # model.track() purely to obtain IDs -- but that whole-frame pass
        # downscales 1920px to imgsz and loses the small bikes tiling just
        # recovered, so every distant vehicle vanished from the result. Tracking
        # the merged boxes with a lightweight IoU tracker keeps them all.
        tracked = self._iou_tracker.update(merged)

        return self._parse_tracked_boxes(tracked, frame)

    # ------------------------------------------------------------------
    # RESULT PARSING (shared between single & tiled)
    # ------------------------------------------------------------------
    def _parse_results(self, results, frame, scale: float,
                       w_frame: int, h_frame: int) -> list[Detection]:
        detections = []
        if not results:
            return detections

        r = results[0]
        if r.boxes is None or r.boxes.id is None:
            return detections

        boxes = r.boxes
        for i in range(len(boxes)):
            cls_id   = int(boxes.cls[i])
            conf     = float(boxes.conf[i])
            track_id = int(boxes.id[i])
            xyxy     = boxes.xyxy[i].cpu().numpy()
            x1, y1, x2, y2 = map(float, xyxy)

            # Rescale from inference resolution back to original frame
            if scale != 1.0:
                inv = 1.0 / scale
                x1, x2 = x1 * inv, x2 * inv
                y1, y2 = y1 * inv, y2 * inv

            if cls_id == settings.PERSON_COCO_CLASS:
                # Filter wide+short boxes that are likely animals
                if is_likely_animal_person((x1, y1, x2, y2), w_frame, h_frame):
                    continue
                detections.append(Detection(
                    (x1, y1, x2, y2), conf, "Person", track_id,
                    is_person=True, coco_class_id=cls_id
                ))
                continue

            if cls_id in ANIMAL_COCO_CLASSES:
                continue

            # Reject non-vehicle structural geometry (pipes, poles, railings, wall edges)
            if is_invalid_vehicle_geometry((x1, y1, x2, y2)):
                continue

            # Truck class (7) requires higher confidence threshold to avoid false positives on background objects
            if cls_id == 7 and conf < getattr(settings, "TRUCK_CONFIDENCE_THRESHOLD", 0.35):
                continue

            # A box clipped by the frame edge, or cut by the focus-area
            # boundary, shows only part of the vehicle -- the size/shape rules
            # must not run on it. See classify_vehicle's `truncated` branch.
            truncated = is_edge_truncated((x1, y1, x2, y2), w_frame, h_frame)
            if not truncated and not self.roi_cropped:
                # Skipped when the caller already cropped to the focus area:
                # these coordinates are then CROP-relative, while the zone
                # polygons are stored as fractions of the FULL frame, so the
                # comparison would be against a wrongly-scaled polygon. The
                # crop's own edge test above covers the same case anyway.
                truncated = mask_manager.straddles_focus_edge(
                    self.cam_id, (x1, y1, x2, y2), w_frame, h_frame)

            vehicle_type = classify_vehicle(cls_id, (x1, y1, x2, y2),
                                            w_frame, h_frame, truncated=truncated)

            center_x, center_y = (x1 + x2) / 2, (y1 + y2) / 2
            # FastSAM centroid on GPU
            if self._use_fastsam:
                try:
                    sam_res = self.fastsam(
                        frame,
                        bboxes=[x1, y1, x2, y2],
                        device=settings.DEVICE, verbose=False
                    )
                    if sam_res and sam_res[0].masks is not None:
                        mask = sam_res[0].masks.data[0].cpu().numpy()
                        ys, xs = np.where(mask > 0)
                        if len(xs):
                            center_x, center_y = float(np.mean(xs)), float(np.mean(ys))
                except Exception:
                    pass

            det = Detection((x1, y1, x2, y2), conf, vehicle_type, track_id,
                            is_person=False, coco_class_id=cls_id)
            det.center = (center_x, center_y)
            detections.append(det)

        detections = _suppress_container_boxes(detections)

        # Sort by confidence so tracker assigns IDs to strongest detections first
        detections.sort(key=lambda d: d.confidence, reverse=True)
        return detections

    def _make_detection(self, x1, y1, x2, y2, conf, cls_id, track_id,
                        w_frame, h_frame, frame):
        """Turn one box into a classified Detection, or None to skip it.

        Shared by the single-frame and tiled paths so both classify, filter
        animals, and handle truncation identically.
        """
        if cls_id == settings.PERSON_COCO_CLASS:
            if is_likely_animal_person((x1, y1, x2, y2), w_frame, h_frame):
                return None
            return Detection((x1, y1, x2, y2), conf, "Person", track_id,
                             is_person=True, coco_class_id=cls_id)
        if cls_id in ANIMAL_COCO_CLASSES:
            return None

        # Reject non-vehicle structural geometry (pipes, poles, railings, wall edges)
        if is_invalid_vehicle_geometry((x1, y1, x2, y2)):
            return None

        # Truck class (7) requires higher confidence threshold to avoid false positives on background objects
        if cls_id == 7 and conf < getattr(settings, "TRUCK_CONFIDENCE_THRESHOLD", 0.35):
            return None

        truncated = is_edge_truncated((x1, y1, x2, y2), w_frame, h_frame)
        if not truncated and not self.roi_cropped:
            truncated = mask_manager.straddles_focus_edge(
                self.cam_id, (x1, y1, x2, y2), w_frame, h_frame)

        vehicle_type = classify_vehicle(cls_id, (x1, y1, x2, y2),
                                        w_frame, h_frame, truncated=truncated)
        det = Detection((x1, y1, x2, y2), conf, vehicle_type, track_id,
                        is_person=False, coco_class_id=cls_id)
        det.center = ((x1 + x2) / 2, (y1 + y2) / 2)
        return det

    def _parse_tracked_boxes(self, tracked, frame) -> list:
        """Build Detections from the IoU tracker's output (tiled path).

        `tracked` items are (x1, y1, x2, y2, conf, cls_id, track_id) already in
        full-frame coordinates.
        """
        h_frame, w_frame = frame.shape[:2]
        detections = []
        for x1, y1, x2, y2, conf, cls_id, track_id in tracked:
            det = self._make_detection(x1, y1, x2, y2, conf, cls_id, track_id,
                                       w_frame, h_frame, frame)
            if det is not None:
                detections.append(det)

        detections = _suppress_container_boxes(detections)
        detections.sort(key=lambda d: d.confidence, reverse=True)
        return detections
