"""Detect and track road vehicles in a video."""
import argparse
from collections import Counter
import json
from pathlib import Path


VEHICLES = {"car", "truck", "bus", "motorcycle", "bicycle"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("output", type=Path, help="New directory for the annotated video and JSONL.")
    parser.add_argument("--weights", type=Path, default=Path(__file__).with_name("yolo11n.pt"))
    parser.add_argument("--max-frames", type=int)
    parser.add_argument('--imgsz', type=int, default=640)
    args = parser.parse_args()
    if args.imgsz <= 0:
        parser.error('--imgsz must be positive')
    if not args.weights.is_file():
        parser.error(f"Missing weights: {args.weights}")
    if args.max_frames is not None and args.max_frames <= 0:
        parser.error("--max-frames must be positive")

    import cv2
    import torch
    from ultralytics import YOLO

    torch.set_num_threads(4)
    model = YOLO(args.weights)
    classes = [index for index, name in model.names.items() if name in VEHICLES]
    if not classes:
        parser.error("The model has no supported vehicle classes")
    video = cv2.VideoCapture(str(args.video))
    fps = video.get(cv2.CAP_PROP_FPS)
    if not video.isOpened() or not fps > 0:
        video.release()
        parser.error(f"Cannot open a video with valid FPS: {args.video}")

    writer = None
    frame_index = 0
    tracks = Counter()
    try:
        args.output.mkdir(parents=True, exist_ok=False)
        with (args.output / "vehicles.jsonl").open("x", encoding="utf-8") as output:
            while args.max_frames is None or frame_index < args.max_frames:
                ok, frame = video.read()
                if not ok:
                    break
                result = model.track(frame, persist=True, tracker="bytetrack.yaml",
                                     classes=classes, conf=0.1, imgsz=args.imgsz, device="cpu",
                                     verbose=False)[0]
                boxes = result.boxes
                observations = []
                if boxes is not None and len(boxes):
                    identifiers = boxes.id.int().tolist() if boxes.id is not None else [None] * len(boxes)
                    for bbox, category, confidence, identifier in zip(
                        boxes.xyxy.tolist(), boxes.cls.int().tolist(),
                        boxes.conf.tolist(), identifiers,
                    ):
                        observations.append({
                            "class": result.names[category],
                            "score": round(confidence, 4),
                            "track_id": identifier,
                            "bbox_xyxy": [round(value, 1) for value in bbox],
                        })
                        if identifier is not None:
                            tracks[identifier] += 1
                timestamp = video.get(cv2.CAP_PROP_POS_MSEC)
                if timestamp <= 0:
                    timestamp = frame_index * 1000 / fps
                output.write(json.dumps({"frame_index": frame_index, "timestamp_ms": round(timestamp),
                                         "vehicles": observations}) + "\n")
                if writer is None:
                    height, width = frame.shape[:2]
                    writer = cv2.VideoWriter(str(args.output / "tracked.mp4"),
                                            cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
                    if not writer.isOpened():
                        raise RuntimeError("Could not create tracked.mp4")
                writer.write(result.plot())
                frame_index += 1
        if not frame_index:
            raise RuntimeError("No frames decoded")
    finally:
        video.release()
        if writer is not None:
            writer.release()
    print(f"Processed {frame_index} frames; track IDs: {len(tracks)}; "
          f"IDs observed more than once: {sum(count > 1 for count in tracks.values())}")


if __name__ == "__main__":
    main()

