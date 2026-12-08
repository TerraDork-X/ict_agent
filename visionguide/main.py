import json
import math
import sys
from argparse import ArgumentParser
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter

import cv2
import numpy as np

from src.obstacle import load_obstacle_model
from src.risk import EventTimeline, SceneAnalyzer
from src.tactile import load_tactile_model
from src.tracking import ByteTrack, Tracker


def infer_frame(image, models, *, as_json, tracker=None, plot=False, analyzer=None, timestamp_ms=None, motion_unreliable=False):
    plots = {}
    summaries = {}
    tactile_mask = np.zeros(image.shape[:2], dtype=bool)
    for label, model in models.items():
        start = perf_counter()
        confidence = .1 if label == "obstacle" and isinstance(tracker, ByteTrack) else .25
        (result,) = model.predict(
            image, device="cpu", imgsz=640, verbose=False,
            retina_masks=analyzer is not None, conf=confidence,
        )
        elapsed_ms = (perf_counter() - start) * 1000
        if as_json:
            boxes = result.boxes
            detections = []
            if boxes is not None:
                for xyxy, confidence, class_id in zip(
                    boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.int().tolist()
                ):
                    detections.append({
                        "class_id": class_id,
                        "class_name": result.names[class_id],
                        "confidence": confidence,
                        "xyxy": xyxy,
                    })
            summaries[label] = {
                "task": model.task,
                "count": len(result),
                "elapsed_ms": round(elapsed_ms, 1),
                "detections": detections,
            }
        else:
            print(f"{label}: task={model.task}, detections={len(result)}, elapsed={elapsed_ms:.1f} ms")

        if analyzer is not None and label == "tactile" and result.masks is not None:
            tactile_mask = result.masks.data.any(dim=0).cpu().numpy()
        if plot:
            plots[label] = result.plot()

    obstacles = summaries.get("obstacle", {}).get("detections", [])
    if tracker is not None:
        tracker.update(obstacles)
    if analyzer is not None:
        tactile = summaries.get("tactile", {}).get("detections", [])
        confidence = max((item["confidence"] for item in tactile), default=None)
        summaries["scene"] = analyzer.analyze(
            tactile_mask, obstacles, timestamp_ms=timestamp_ms, confidence=confidence,
            motion_unreliable=motion_unreliable,
        )

    return summaries, plots


def load_models(focus=None):
    loaders = {"tactile": load_tactile_model, "obstacle": load_obstacle_model}
    return {label: load() for label, load in loaders.items() if focus is None or label == focus}


class VisionSession:
    """Keep analysis state for a single ordered frame stream."""

    def __init__(self, tracker_name="iou", focus=None, *, models=None):
        self.models = load_models(focus) if models is None else models
        self.tracker = None
        if focus != "tactile":
            self.tracker = Tracker() if tracker_name == "iou" else ByteTrack()
        self.analyzer = None if focus == "obstacle" else SceneAnalyzer()
        self.previous_gray = None
        self.frame_index = 0

    def process(self, frame, timestamp_ms=None, *, plot=False):
        gray = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (160, 90))
        motion_unreliable = self.previous_gray is not None and (
            float(cv2.absdiff(gray, self.previous_gray).mean()) > 25
        )
        summaries, plots = infer_frame(
            frame, self.models, as_json=True, tracker=self.tracker, plot=plot,
            analyzer=self.analyzer, timestamp_ms=timestamp_ms, motion_unreliable=motion_unreliable,
        )
        record = {"frame": self.frame_index, "timestamp_ms": timestamp_ms, **summaries}
        self.previous_gray = gray
        self.frame_index += 1
        return record, plots


def new_results_dir():
    results_dir = Path(__file__).resolve().parent / "results"
    results_dir.mkdir(exist_ok=True)
    return Path(mkdtemp(prefix="run-", dir=results_dir))


def annotate_video_frame(plots, summaries):
    tactile, obstacle = plots.get("tactile"), plots.get("obstacle")
    scene = summaries.get("scene", {})
    for x, y in scene.get("centerline", []):
        cv2.circle(tactile, (round(x), y), 2, (255, 255, 0), -1)
    occupied_ids = {event["track_id"] for event in scene.get("events", []) if "track_id" in event and event["risk_level"] in {"R2", "R3"}}
    for detection in summaries.get("obstacle", {}).get("detections", []):
        x1, y1, x2, y2 = map(round, detection["xyxy"])
        track_id = detection["track_id"]
        occupied = track_id in occupied_ids
        color = (0, 0, 255) if occupied else (0, 190, 0)
        label = f"ID {track_id}: {detection['class_name']}"
        if occupied:
            label += " | possible occupation"
        cv2.rectangle(obstacle, (x1, y1), (x2, y2), color, 2)
        cv2.putText(obstacle, label, (max(0, x1), max(15, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return np.concatenate(tuple(plots.values()), axis=1)


def analyze_video(path, *, save_video=False, tracker_name="iou", max_frames=None, focus=None):
    writer = None
    output_path = None
    capture = cv2.VideoCapture(path if isinstance(path, int) else str(path))
    try:
        if not capture.isOpened():
            raise ValueError(f"Cannot open video: {path}")
        ok, frame = capture.read()
        if not ok:
            raise ValueError(f"No readable frames in video: {path}")

        fps = capture.get(cv2.CAP_PROP_FPS)
        fps = fps if math.isfinite(fps) and fps > 0 else None
        if save_video:
            if fps is None:
                raise ValueError(f"Cannot determine video frame rate: {path}")
            height, width = frame.shape[:2]
            output_path = new_results_dir() / "annotated.mp4"
            writer = cv2.VideoWriter(
                str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                ((width + width % 2) * (2 if focus is None else 1), height + height % 2),
            )
            if not writer.isOpened():
                raise ValueError(f"Cannot create annotated video: {output_path}")

        session = VisionSession(tracker_name, focus)
        timeline = EventTimeline() if save_video else None
        frame_index = 0
        start_capture = perf_counter()
        while ok:
            timestamp_ms = round(frame_index * 1000 / fps, 1) if fps is not None else None
            if isinstance(path, int):
                timestamp_ms = round((perf_counter() - start_capture) * 1000, 1)
            record, plots = session.process(frame, timestamp_ms, plot=save_video)
            if writer is not None:
                annotated = annotate_video_frame(plots, record)
                pad_right = (frame.shape[1] % 2) * len(plots)
                if annotated.shape[0] % 2 or pad_right:
                    annotated = cv2.copyMakeBorder(
                        annotated, 0, annotated.shape[0] % 2, 0, pad_right, cv2.BORDER_REPLICATE
                    )
                writer.write(annotated)
            if timeline is not None:
                timeline.update(frame_index, timestamp_ms, record.get("scene", {}).get("events", []))
            print(json.dumps(record, ensure_ascii=False), flush=True)
            frame_index += 1
            if max_frames is not None and frame_index >= max_frames:
                break
            ok, frame = capture.read()
    finally:
        capture.release()
        if writer is not None:
            writer.release()

    if output_path is not None:
        report_path = output_path.with_name("events.json")
        report_path.write_text(
            json.dumps({"frames": frame_index, "fps": fps, "events": timeline.intervals()},
                       ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"Event report: {report_path}", file=sys.stderr)
        print(f"Saved {output_path}", file=sys.stderr)


def main(focus=None) -> None:
    parser = ArgumentParser(description="Run both VisionGuide models on CPU.")
    parser.add_argument("image", nargs="?", type=Path, help="Input image path")
    stream = parser.add_mutually_exclusive_group()
    stream.add_argument("--video", type=Path, help="Analyze a video and emit one JSON object per frame")
    stream.add_argument("--camera", type=int, help="Analyze an OpenCV camera index")
    parser.add_argument("--tracker", choices=("iou", "bytetrack"), default="iou")
    parser.add_argument("--max-frames", type=int, help="Stop after processing this many stream frames")
    parser.add_argument("--save-video", action="store_true", help="Save side-by-side annotations for --video")
    parser.add_argument("--analyze", action="store_true", help="Include tactile geometry and risk in JSON")
    parser.add_argument("--json", action="store_true", help="Print results as JSON")
    args = parser.parse_args()

    if args.max_frames is not None and args.max_frames < 1:
        parser.error("--max-frames must be positive.")
    source = args.camera if args.camera is not None else args.video
    if args.save_video and source is None:
        parser.error("--save-video requires --video or --camera.")

    if source is not None:
        if args.image is not None:
            parser.error("Choose an input image or --video.")
        try:
            analyze_video(source, save_video=args.save_video, tracker_name=args.tracker, max_frames=args.max_frames, focus=focus)
        except ValueError as error:
            parser.error(str(error))
        return

    if args.analyze:
        args.json = True

    if args.image is None:
        image = np.zeros((640, 640, 3), dtype=np.uint8)
    else:
        try:
            image = cv2.imdecode(np.frombuffer(args.image.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
        except (OSError, cv2.error) as error:
            parser.error(f"Cannot read image {args.image}: {error}")
        if image is None:
            parser.error(f"Unsupported or invalid image: {args.image}")

    tracker = Tracker() if args.analyze and focus != "tactile" else None
    analyzer = SceneAnalyzer(1) if args.analyze and focus != "obstacle" else None
    summaries, plots = infer_frame(
        image, load_models(focus), as_json=args.json, tracker=tracker,
        plot=args.image is not None, analyzer=analyzer
    )
    if plots:
        output_dir = new_results_dir()
        for label, plot in plots.items():
            output_path = output_dir / f"{label}.png"
            if not cv2.imwrite(str(output_path), plot):
                raise OSError(f"Cannot save image: {output_path}")
            if args.json:
                summaries[label]["output_image"] = str(output_path)
            else:
                print(f"Saved {output_path}")

    if args.json:
        print(json.dumps(summaries, ensure_ascii=False))


if __name__ == "__main__":
    main()
