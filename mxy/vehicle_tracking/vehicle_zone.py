"""Report vehicle transitions relative to a fixed, manually marked image region."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import cv2
import numpy as np

from vehicle_filter import draw_vehicles


@dataclass
class TrackState:
    last_ms: int
    inside: bool | None = None
    candidate: bool | None = None
    consecutive: int = 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("observations", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8-sig"))
    normalized = np.asarray(cfg["polygon"], dtype=np.float32)
    if normalized.ndim != 2 or normalized.shape[1] != 2 or len(normalized) < 3 or not (
        np.isfinite(normalized).all() and ((normalized >= 0) & (normalized <= 1)).all()
    ) or cv2.contourArea(normalized) == 0:
        parser.error("Polygon needs three or more normalized vertices and a nonzero area.")
    first, last = cfg["first_frame"], cfg["last_frame"]
    if not 0 <= first <= last:
        parser.error("Invalid frame range.")
    video = cv2.VideoCapture(str(args.video))
    fps = video.get(cv2.CAP_PROP_FPS)
    if not video.isOpened() or not fps > 0:
        video.release()
        parser.error("Cannot open source video.")
    writer = None
    states = {}
    counts = {}
    seen = 0
    try:
        args.output.mkdir(parents=True, exist_ok=False)
        with args.observations.open(encoding="utf-8") as source, (
            args.output / "zone_events.jsonl"
        ).open("x", encoding="utf-8") as sink:
            def emit(kind, track_id, row):
                counts[kind] = counts.get(kind, 0) + 1
                sink.write(json.dumps({
                    "type": kind, "track_id": track_id, "zone_id": cfg["zone_id"],
                    "frame_index": row["frame_index"], "timestamp_ms": row["timestamp_ms"],
                }) + "\n")

            for index, line in enumerate(source):
                if index > last:
                    break
                row = json.loads(line)
                ok, frame = video.read()
                if not ok or row["frame_index"] != index:
                    raise ValueError(f"Video and observations disagree at frame {index}.")
                if index < first:
                    continue
                at = row["timestamp_ms"]
                height, width = frame.shape[:2]
                if writer is None:
                    polygon = (normalized * [width, height]).astype(np.int32)
                    writer = cv2.VideoWriter(str(args.output / "zone_demo.mp4"),
                                            cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
                    if not writer.isOpened():
                        raise RuntimeError("Cannot create zone video.")
                for track_id, state in list(states.items()):
                    if at - state.last_ms > 300:
                        if state.inside:
                            emit("lost_inside", track_id, row)
                        del states[track_id]

                cv2.polylines(frame, [polygon], True, (255, 230, 50), max(2, width // 640))
                cv2.putText(frame, cfg["display_label"], tuple(polygon[0] - [0, 16]),
                            cv2.FONT_HERSHEY_SIMPLEX, width / 1740, (255, 230, 50), 4)
                for vehicle in row["vehicles"]:
                    uid = vehicle["track_id"]
                    if uid is None:
                        continue
                    x1, _, x2, y2 = vehicle["bbox_xyxy"]
                    point = ((x1 + x2) / 2, y2)
                    inside = cv2.pointPolygonTest(polygon, point, False) >= 0
                    state = states.setdefault(uid, TrackState(at))
                    state.last_ms = at
                    state.consecutive = state.consecutive + 1 if inside == state.candidate else 1
                    state.candidate = inside
                    if state.consecutive == 2 and inside != state.inside:
                        if state.inside is not None:
                            emit("entered" if inside else "exited", uid, row)
                        elif inside:
                            emit("first_seen_inside", uid, row)
                        state.inside = inside
                    cv2.circle(frame, tuple(map(round, point)), max(4, width // 320),
                               (0, 180, 255) if state.inside else (85, 225, 85), -1)
                draw_vehicles(frame, row["vehicles"])
                writer.write(frame)
                seen += 1
        if seen != last - first + 1:
            raise ValueError("The specified frame range was incomplete.")
    finally:
        video.release()
        if writer is not None:
            writer.release()
    print(f"Frames: {seen}; events: {counts}")


if __name__ == "__main__":
    main()
