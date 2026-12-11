"""Track bicycles and motorcycles in a manually chosen road region."""
import argparse
from collections import Counter
import json
from pathlib import Path

import cv2
from PIL import Image
import torch
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("tracker", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--roi", type=int, nargs=4, required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int, required=True)
    parser.add_argument('--imgsz', type=int, default=640)
    args = parser.parse_args()
    if args.imgsz <= 0:
        parser.error('--imgsz must be positive')
    if not 0 <= args.start < args.stop:
        parser.error("Invalid frame range")
    if not args.weights.is_file() or not args.tracker.is_file():
        parser.error("Missing model weights or tracker configuration")

    torch.set_num_threads(4)
    model = YOLO(args.weights)
    classes = [key for key, name in model.names.items() if name in {"motorcycle", "bicycle"}]
    cap = cv2.VideoCapture(str(args.video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not cap.isOpened() or not fps > 0:
        cap.release()
        parser.error("Could not open video")
    left, top, right, bottom = args.roi
    if not (0 <= left < right <= cap.get(cv2.CAP_PROP_FRAME_WIDTH)
            and 0 <= top < bottom <= cap.get(cv2.CAP_PROP_FRAME_HEIGHT)):
        cap.release()
        parser.error("ROI lies outside the video")
    args.output.mkdir(parents=True, exist_ok=False)
    counts = Counter()
    previews = []
    try:
        with (args.output / "two_wheeler_roi.jsonl").open("x", encoding="utf-8") as log:
            for index in range(args.stop):
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError(f"Could not decode frame {index}")
                if index < args.start:
                    continue
                crop = frame[top:bottom, left:right]
                result = model.track(crop, persist=True, tracker=str(args.tracker),
                                     classes=classes, conf=0.1, imgsz=args.imgsz,
                                     device="cpu", verbose=False)[0]
                vehicles = []
                for box in result.boxes:
                    if box.id is None:
                        continue
                    uid = int(box.id.item())
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    vehicles.append({
                        "track_id": uid, "class": result.names[int(box.cls.item())],
                        "score": round(box.conf.item(), 3),
                        "bbox_xyxy": [x1 + left, y1 + top, x2 + left, y2 + top],
                    })
                    counts[uid] += 1
                log.write(json.dumps({"frame_index": index, "vehicles": vehicles}) + "\n")
                if (index - args.start) % 4 == 0:
                    preview = Image.fromarray(cv2.cvtColor(result.plot(), cv2.COLOR_BGR2RGB))
                    preview.thumbnail((460, 470))
                    previews.append(preview)
    finally:
        cap.release()
    previews[0].save(args.output / "preview.gif", save_all=True, append_images=previews[1:],
                     duration=round(4000 / fps), loop=0)
    print(f"Track observations: {counts.most_common()}")


if __name__ == "__main__":
    main()

