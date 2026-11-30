def box_iou(first, second):
    x1, y1, x2, y2 = first
    a1, b1, a2, b2 = second
    intersection = max(0, min(x2, a2) - max(x1, a1)) * max(0, min(y2, b2) - max(y1, b1))
    union = (x2 - x1) * (y2 - y1) + (a2 - a1) * (b2 - b1) - intersection
    return intersection / union if union > 0 else 0.0


class Tracker:
    def __init__(self):
        self.previous = {}
        self.next_id = 1

    def update(self, detections):
        candidates = self.previous.copy()
        current = {}
        for detection in detections:
            scores = [(box_iou(box, detection["xyxy"]), track_id)
                      for track_id, (category, box) in candidates.items()
                      if category == detection["class_id"]]
            score, track_id = max(scores, default=(0.0, 0))
            if score >= 0.3:
                del candidates[track_id]
            else:
                track_id = self.next_id
                self.next_id += 1
            detection["track_id"] = track_id
            current[track_id] = (detection["class_id"], detection["xyxy"])
        self.previous = current
        return detections


class ByteTrack:
    """Adapt Ultralytics ByteTrack to the detections used by the fusion pipeline."""

    def __init__(self):
        from importlib.util import find_spec
        from types import SimpleNamespace

        if find_spec("lap") is None:
            raise ValueError("ByteTrack requires lap; install requirements-bytetrack.txt, or use --tracker iou.")
        from ultralytics.trackers.byte_tracker import BYTETracker

        self.next_provisional_id = -1
        self.tracker = BYTETracker(SimpleNamespace(
            track_high_thresh=.25, track_low_thresh=.10, new_track_thresh=.25,
            track_buffer=30, match_thresh=.8, fuse_score=True,
        ))

    def update(self, detections):
        import numpy as np
        from ultralytics.engine.results import Boxes

        rows = np.array([item["xyxy"] + [item["confidence"], item["class_id"]]
                         for item in detections], dtype=np.float32).reshape(-1, 6)
        boxes = Boxes(rows, orig_shape=(0, 0))
        tracks = self.tracker.update(boxes)
        identities = {int(track[-1]): int(track[4]) for track in tracks}
        for index, item in enumerate(detections):
            if index in identities:
                item["track_id"] = identities[index]
            else:
                item["track_id"] = self.next_provisional_id
                self.next_provisional_id -= 1
        return detections
