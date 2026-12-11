"""Compare two trackers at two image sizes on the same night clip."""
from collections import Counter
import statistics
from time import perf_counter

import cv2
import torch
from ultralytics import YOLO

from vehicle_audit import VEHICLES, far_points, get_match, matching, root, target


def run(tracker, size, start, stop, mask=None):
    net = YOLO(root / "yolo11n.pt")
    classes = [i for i, label in net.names.items() if label in VEHICLES]
    cap = cv2.VideoCapture(str(root / "night_traffic.webm"))
    records, times = {}, []
    try:
        for index in range(stop + 1):
            ok, image = cap.read()
            if not ok:
                raise RuntimeError(f"Could not decode frame {index}")
            if index < start:
                continue
            if mask and index in mask:
                x1, y1, x2, y2 = map(round, target[index])
                image[max(y1 - 25, 0):y2 + 25, max(x1 - 25, 0):x2 + 25] = 0
            before = perf_counter()
            result = net.track(image, persist=True, tracker=f"{tracker}.yaml",
                               classes=classes, conf=0.1, imgsz=size, device="cpu", verbose=False)[0]
            times.append((perf_counter() - before) * 1000)
            boxes = result.boxes
            ids = boxes.id.int().tolist() if boxes.id is not None else [None] * len(boxes)
            records[index] = [
                (uid, bbox, net.names[int(category)], float(score))
                for uid, bbox, category, score in zip(
                    ids, boxes.xyxy.tolist(), boxes.cls.tolist(), boxes.conf.tolist()
                )
            ]
    finally:
        cap.release()
    return records, times[5:]


def main():
    torch.set_num_threads(4)
    for tracker in ("bytetrack", "botsort"):
        for size in (640, 960):
            rows, times = run(tracker, size, 0, max(far_points))
            hits = [index for index, point in far_points.items() if matching(rows[index], point)]
            p90 = statistics.quantiles(times, n=10)[-1]
            print(f"{tracker} {size}: hits={hits}, median={statistics.median(times):.1f}ms, "
                  f"p90={p90:.1f}ms", flush=True)
        for width in (6, 30):
            start, end = 158, 158 + width
            rows, _ = run(tracker, 640, 125, end + 12, range(start, end))
            _, previous, _ = get_match(rows, start - 1)
            recovery = next(((index, uid) for index in range(end, end + 13)
                             for overlap, uid, _ in [get_match(rows, index)]
                             if overlap >= 0.5 and uid is not None), None)
            print(f"{tracker} mask={width}: before={previous}, recovery={recovery}", flush=True)
        rows, _ = run(tracker, 640, 220, 355)
        ids = Counter(uid for boxes in rows.values() for uid, _, _, _ in boxes if uid is not None)
        print(f"{tracker} crowded section: {len(ids)} track IDs, "
              f"{sum(n == 1 for n in ids.values())} one-frame IDs", flush=True)


if __name__ == "__main__":
    main()
