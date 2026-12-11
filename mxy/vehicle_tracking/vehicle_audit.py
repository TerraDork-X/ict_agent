"""Audit far-vehicle candidates and controlled track interruptions on the night clip."""
import json
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

root = Path(__file__).resolve().parent
VEHICLES = {"car", "bus", "truck", "motorcycle", "bicycle"}
raw = [json.loads(line) for line in (root / "night_result" / "vehicles.jsonl").read_text().splitlines()]
target = {r["frame_index"]: next((b["bbox_xyxy"] for b in r["vehicles"] if b["track_id"] == 39), None)
          for r in raw}
# Manually selected headlight centers, in normalized image coordinates.
far_points = {35: (0.50, 0.49), 45: (0.54, 0.49), 85: (0.46, 0.49),
              95: (0.47, 0.49), 105: (0.48, 0.49), 115: (0.49, 0.49)}


def iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1])
    return w * h / max(area - w * h, 1)


def replay(start, stop, size, mask=None):
    model = YOLO(root / "yolo11n.pt")
    categories = [i for i, name in model.names.items() if name in VEHICLES]
    cap = cv2.VideoCapture(str(root / "night_traffic.webm"))
    result = {}
    try:
        for index in range(stop + 1):
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f"Could not decode frame {index}")
            if index < start:
                continue
            if mask is not None and index in mask:
                x1, y1, x2, y2 = map(round, target[index])
                pad = 25
                frame[max(y1-pad,0):y2+pad, max(x1-pad,0):x2+pad] = 0
            boxes = model.track(frame, persist=True, tracker="bytetrack.yaml",
                                classes=categories, conf=0.1, imgsz=size, device="cpu",
                                verbose=False)[0].boxes
            ids = boxes.id.int().tolist() if boxes.id is not None else [None] * len(boxes)
            result[index] = [(uid, coord, model.names[int(category)], round(score, 3))
                             for uid, coord, category, score in zip(
                                 ids, boxes.xyxy.tolist(), boxes.cls.tolist(), boxes.conf.tolist())]
    finally:
        cap.release()
    return result


def matching(boxes, point):
    x, y = point[0] * 3840, point[1] * 2160
    return [(uid, label, score) for uid, (x1, y1, x2, y2), label, score in boxes
            if x1 <= x <= x2 and y1 <= y <= y2]


def get_match(rows, index):
    matches = [(iou(coords, target[index]), uid, name) for uid, coords, name, _ in rows[index]]
    return max(matches, default=(0, None, None), key=lambda box: box[0])


def main():
    torch.set_num_threads(4)
    larger = replay(0, max(far_points), 960)
    for index, point in far_points.items():
        original = [(v["track_id"], v["bbox_xyxy"], v["class"], v["score"])
                    for v in raw[index]["vehicles"]]
        print(f"Frame {index}: 640={matching(original, point)} "
              f"960={matching(larger[index], point)}", flush=True)
    for duration in (6, 30):
        start, end = 158, 158 + duration
        contaminated = replay(125, end + 12, 640, range(start, end))
        before = get_match(contaminated, start - 1)
        hits = [(index, *get_match(contaminated, index)) for index in range(end, end + 13)]
        recovered = next((item for item in hits if item[1] >= 0.5 and item[2] is not None), None)
        during = sum(get_match(contaminated, index)[0] >= 0.5 for index in range(start, end))
        print(f"Mask {duration} frames: before={before}, overlapping boxes while masked={during}, "
              f"recovered={recovered}", flush=True)


if __name__ == "__main__":
    main()
