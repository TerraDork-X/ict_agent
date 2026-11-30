import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np
import torch
from ultralytics.engine.results import Results

import main
from src.risk import EventTimeline, SceneAnalyzer


class VideoAnalysisTest(unittest.TestCase):
    def test_track_id_persists_when_obstacle_enters_tactile_area(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "synthetic.avi"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 5, (100, 100))
            try:
                self.assertTrue(writer.isOpened())
                for _ in range(2):
                    writer.write(np.zeros((100, 100, 3), dtype=np.uint8))
            finally:
                writer.release()

            image = np.zeros((100, 100, 3), dtype=np.uint8)
            masks = torch.zeros((1, 100, 100), dtype=torch.uint8)
            masks[:, :, 40:60] = 1
            tactile_result = Results(
                image, str(path), {0: "tactile"},
                boxes=torch.tensor([[40, 0, 60, 100, .9, 0]]), masks=masks,
            )
            obstacle_results = [
                Results(image, str(path), {0: "person"}, boxes=torch.tensor([box]))
                for box in ([25, 30, 40, 55, .9, 0], [31, 30, 46, 55, .9, 0])
            ]
            with patch.object(main, "load_tactile_model") as tactile, patch.object(
                main, "load_obstacle_model"
            ) as obstacle, patch.object(
                main, "new_results_dir", return_value=Path(directory)
            ), patch.object(
                main, "SceneAnalyzer", return_value=SceneAnalyzer(1)
            ), redirect_stdout(io.StringIO()) as output, redirect_stderr(io.StringIO()) as status:
                tactile.return_value.task = "segment"
                tactile.return_value.predict.return_value = [tactile_result]
                obstacle.return_value.task = "detect"
                obstacle.return_value.predict.side_effect = [[result] for result in obstacle_results]
                main.analyze_video(path, save_video=True)

            saved_path = Path(directory) / "annotated.mp4"
            self.assertIn(f"Saved {saved_path}", status.getvalue().splitlines())
            report = json.loads((Path(directory) / "events.json").read_text())
            self.assertEqual(report["frames"], 2)
            self.assertEqual(len(report["events"]), 1)
            self.assertEqual(report["events"][0]["start_ms"], 200.0)
            self.assertEqual(report["events"][0]["end_frame"], 1)
            capture = cv2.VideoCapture(str(saved_path))
            try:
                self.assertTrue(capture.isOpened())
                self.assertAlmostEqual(capture.get(cv2.CAP_PROP_FPS), 5)
                for _ in range(2):
                    ok, frame = capture.read()
                    self.assertTrue(ok)
                    self.assertEqual(frame.shape, (100, 200, 3))
                self.assertFalse(capture.read()[0])
            finally:
                capture.release()

            tactile.assert_called_once_with()
            obstacle.assert_called_once_with()
            first, second = [json.loads(line) for line in output.getvalue().splitlines()]
            self.assertEqual([first["frame"], second["frame"]], [0, 1])
            self.assertEqual([first["timestamp_ms"], second["timestamp_ms"]], [0.0, 200.0])
            track_id = first["obstacle"]["detections"][0]["track_id"]
            self.assertEqual(second["obstacle"]["detections"][0]["track_id"], track_id)
            self.assertEqual(first["scene"]["events"], [])
            event, = second["scene"]["events"]
            self.assertEqual(event["event_type"], "possible_tactile_occupation")
            self.assertEqual(event["risk_level"], "R2")
            self.assertEqual(event["details"]["track_id"], track_id)

            plots = {"tactile": image.copy(), "obstacle": image.copy()}
            annotated = main.annotate_video_frame(plots, second)
            self.assertEqual(annotated.shape, (100, 200, 3))
            np.testing.assert_array_equal(annotated[70, 50], [255, 255, 0])
            np.testing.assert_array_equal(annotated[55, 140], [0, 0, 255])


class EventTimelineTest(unittest.TestCase):
    def test_merges_consecutive_frames_and_splits_at_gaps(self):
        timeline = EventTimeline()
        obstacle = {"type": "possible_tactile_occupation", "level": "high", "track_id": 1}
        timeline.update(0, 0, [obstacle])
        timeline.update(1, 200, [obstacle])
        timeline.update(2, 400, [])
        timeline.update(3, 600, [obstacle])
        self.assertEqual(
            [(item["start_frame"], item["end_frame"]) for item in timeline.intervals()],
            [(0, 1), (3, 3)],
        )
