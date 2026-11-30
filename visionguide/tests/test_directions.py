import unittest
from importlib.util import find_spec

import numpy as np

from src.occupancy_fusion import classify_occupancy
from src.risk import SceneAnalyzer
from src.tracking import ByteTrack


class DirectionValidation(unittest.TestCase):
    def test_same_bicycle_beside_partial_blockage_and_unknown(self):
        mask = np.zeros((100, 100), dtype=bool)
        mask[:, 40:60] = True
        cases = [
            ([20, 15, 39, 80], "beside"),
            ([30, 15, 50, 80], "possible_partial_occupation"),
            ([39, 15, 61, 80], "possible_blockage"),
        ]
        for box, expected in cases:
            self.assertEqual(classify_occupancy(mask, box)[0], expected)
        self.assertEqual(classify_occupancy(mask & False, cases[2][0])[0], "unknown")

        analyzer = SceneAnalyzer()
        for expected in ("R1", "R1", "R3"):
            bike = {"track_id": 1, "class_name": "bicycle", "confidence": .9, "xyxy": cases[2][0]}
            result = analyzer.analyze(mask, [bike])
            event, = result["events"]
            self.assertEqual(event["risk_level"], expected)
            self.assertEqual(event["schema_version"], "0.1")
            self.assertEqual(event["details"]["object_type"], "bicycle")

    def test_gap_requires_three_frames_and_empty_frame_clears_state(self):
        mask = np.zeros((100, 100), dtype=bool)
        mask[:, 40:60] = True
        mask[45:55] = False
        analyzer = SceneAnalyzer()
        for expected in ("unknown", "unknown", "interrupted"):
            result = analyzer.analyze(mask, [])
            self.assertEqual(result["tactile"]["tactile_state"], expected)
        result = analyzer.analyze(mask & False, [])
        self.assertEqual(result["tactile"]["tactile_state"], "unknown")
        self.assertEqual(result["events"][0]["event_type"], "tactile_visibility_unknown")

    def test_motion_suppressed_when_frame_changes_are_unreliable(self):
        mask = np.zeros((100, 100), dtype=bool)
        mask[:, 40:60] = True
        for unreliable, expected in [(False, "possible_approach"), (True, "unknown")]:
            analyzer = SceneAnalyzer()
            for size in (20, 24, 30):
                item = {"track_id": 1, "class_name": "person", "confidence": .9,
                        "xyxy": [5, 5, 5 + size, 5 + size]}
                analyzer.analyze(mask, [item], motion_unreliable=unreliable)
            self.assertEqual(item["motion_trend"], expected)

    @unittest.skipUnless(find_spec("lap"), "ByteTrack optional dependency is missing")
    def test_bytetrack_preserves_identity(self):
        tracker = ByteTrack()
        ids = []
        for shift in (0, 2, 4):
            item, = tracker.update([{"xyxy": [10 + shift, 12, 40 + shift, 65],
                                    "confidence": .9, "class_id": 1}])
            ids.append(item["track_id"])
        self.assertGreater(ids[0], 0)
        self.assertEqual(len(set(ids)), 1)
        self.assertEqual(tracker.update([]), [])
