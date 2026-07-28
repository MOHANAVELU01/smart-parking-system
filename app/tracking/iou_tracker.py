"""
Minimal persistent IoU tracker for the tiled (dense-camera) detection path.

WHY THIS EXISTS
---------------
Dense cameras split the frame into 4 overlapping tiles and detect on each, so a
small bike at the back of a packed lot is seen at usable resolution. Those tile
detections are merged into one full-frame set -- but the old code then THREW
THAT AWAY and re-ran a single full-frame model.track(), whose whole-frame
downscale loses exactly the small bikes tiling recovered. Tiling was pure cost
with no benefit.

The reason for that re-run was track IDs: ByteTrack in Ultralytics is welded to
model inference and cannot be handed a pre-computed box list. So this module
assigns stable IDs to the merged boxes directly -- greedy IoU association,
which is standard and entirely sufficient for parked / slowly-moving vehicles.

It is deliberately simple and self-contained: one instance per camera, no
external state, fully unit-testable without a model or a GPU.
"""
import time


def _iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


class _Track:
    __slots__ = ("id", "box", "cls_id", "conf", "misses", "hits", "last_seen")

    def __init__(self, tid, box, cls_id, conf):
        self.id = tid
        self.box = box
        self.cls_id = cls_id
        self.conf = conf
        self.misses = 0
        self.hits = 1
        self.last_seen = time.time()


class IouTracker:
    """Greedy IoU tracker.

    Args:
        iou_threshold: minimum overlap to treat a detection as the same object.
        max_age:       consecutive missed frames before a track is dropped.
                       Kept small so a departed vehicle's box disappears
                       promptly rather than lingering as a ghost.
        min_hits:      frames a track must be seen before it is reported, which
                       suppresses one-frame flickers from becoming vehicles.
    """

    def __init__(self, iou_threshold=0.3, max_age=15, min_hits=1):
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.min_hits = min_hits
        self._tracks: list[_Track] = []
        self._next_id = 1

    def update(self, detections: list) -> list:
        """Associate detections with existing tracks and assign IDs.

        detections: list of (x1, y1, x2, y2, conf, cls_id).
        Returns:    list of (x1, y1, x2, y2, conf, cls_id, track_id) for the
                    detections that belong to a confirmed track.
        """
        for t in self._tracks:
            t.misses += 1

        # Candidate pairs, best overlap first. Same class only -- a car must
        # not inherit the id of the bike that was parked where it now stands.
        pairs = []
        for di, det in enumerate(detections):
            dbox, dcls = det[:4], det[5]
            for ti, t in enumerate(self._tracks):
                if t.cls_id != dcls:
                    continue
                iou = _iou(dbox, t.box)
                if iou >= self.iou_threshold:
                    pairs.append((iou, di, ti))
        pairs.sort(reverse=True)

        matched_det, matched_trk = set(), set()
        for iou, di, ti in pairs:
            if di in matched_det or ti in matched_trk:
                continue
            det = detections[di]
            t = self._tracks[ti]
            t.box = det[:4]
            t.conf = det[4]
            t.misses = 0
            t.hits += 1
            t.last_seen = time.time()
            matched_det.add(di)
            matched_trk.add(ti)

        # Unmatched detections start new tracks.
        for di, det in enumerate(detections):
            if di in matched_det:
                continue
            self._tracks.append(_Track(self._next_id, det[:4], det[5], det[4]))
            matched_det.add(di)
            self._next_id += 1

        # Retire stale tracks.
        self._tracks = [t for t in self._tracks if t.misses <= self.max_age]

        out = []
        for t in self._tracks:
            if t.misses == 0 and t.hits >= self.min_hits:
                out.append((t.box[0], t.box[1], t.box[2], t.box[3],
                            t.conf, t.cls_id, t.id))
        return out
