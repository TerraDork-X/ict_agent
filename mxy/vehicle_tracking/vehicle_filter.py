"""Filter short-lived vehicle tracks using only the current and previous frames."""
import argparse
from collections import Counter, deque
import json
from pathlib import Path

import cv2


def keep_observations(index, vehicles, history):
    for track_id, samples in list(history.items()):
        while samples and samples[0][0] < index - 4:
            samples.popleft()
        if not samples:
            del history[track_id]

    selected = []
    for vehicle in vehicles:
        track_id = vehicle["track_id"]
        if track_id is None:
            continue
        samples = history.setdefault(track_id, deque(maxlen=5))
        samples.append((index, vehicle["score"]))
        if len(samples) >= 3 and max(score for _, score in samples) >= 0.30:
            selected.append(vehicle)
    return selected


def draw_vehicles(frame, vehicles):
    height, width = frame.shape[:2]
    thickness = max(2, width // 800)
    font = max(0.65, width / 1800)
    for vehicle in vehicles:
        x1, y1, x2, y2 = map(round, vehicle["bbox_xyxy"])
        uid = vehicle["track_id"]
        color = (80, 210, 255)
        text = f"ID {uid} {vehicle['class']} {vehicle['score']:.2f}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
        cv2.putText(frame, text, (max(0, x1), min(height - 1, max(28, y1 - 8))),
                    cv2.FONT_HERSHEY_SIMPLEX, font, color, thickness, cv2.LINE_AA)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("observations", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    video = cv2.VideoCapture(str(args.video))
    fps = video.get(cv2.CAP_PROP_FPS)
    writer = None
    frames = 0
    before, after = Counter(), Counter()
    history = {}
    try:
        if not video.isOpened() or not fps > 0:
            parser.error("The input video could not be opened.")
        args.output.mkdir(parents=True, exist_ok=False)
        with args.observations.open(encoding="utf-8") as source, (
            args.output / "vehicles.jsonl"
        ).open("x", encoding="utf-8") as destination:
            for line in source:
                record = json.loads(line)
                ok, frame = video.read()
                if not ok or record["frame_index"] != frames:
                    raise ValueError(f"Video and JSONL disagree at frame {frames}.")
                raw = record["vehicles"]
                kept = keep_observations(frames, raw, history)
                before.update(v["track_id"] for v in raw)
                after.update(v["track_id"] for v in kept)
                record["vehicles"] = kept
                destination.write(json.dumps(record) + "\n")
                if writer is None:
                    h, w = frame.shape[:2]
                    writer = cv2.VideoWriter(str(args.output / "tracked.mp4"),
                                            cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                    if not writer.isOpened():
                        raise RuntimeError("Cannot create tracked.mp4.")
                draw_vehicles(frame, kept)
                writer.write(frame)
                frames += 1
        if not frames:
            raise ValueError("No input frames.")
    finally:
        video.release()
        if writer is not None:
            writer.release()
    print(f"Frames: {frames}; track IDs: {len(before) - (None in before)} -> {len(after)}")
    print(f"Boxes: {sum(before.values())} -> {sum(after.values())}")
    for uid in (8, 12, 39, 128):
        if uid in before:
            print(f"ID {uid}: {before[uid]} -> {after[uid]} observations")


if __name__ == "__main__":
    main()
