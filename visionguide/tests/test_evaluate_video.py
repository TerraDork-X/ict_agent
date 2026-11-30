import unittest

from evaluate_video import evaluate


class EvaluateVideoTest(unittest.TestCase):
    def test_counts_false_positives_and_missed_classes(self):
        def frame(state, *relations):
            return {
                "scene": {"tactile": {"tactile_state": state}},
                "obstacle": {"detections": [{"occupancy": value} for value in relations]},
            }

        records = {0: frame("normal", "beside"),
                   1: frame("unknown"),
                   2: frame("normal", "beside", "possible_blockage")}
        labels = [
            {"frame": "0", "tactile_state": "normal", "occupancy": "beside"},
            {"frame": "1", "tactile_state": "turning", "occupancy": ""},
            {"frame": "2", "tactile_state": "", "occupancy": "beside"},
        ]
        report = evaluate(records, labels)
        occupancy = report["occupancy"]["per_class"]
        self.assertEqual(occupancy["beside"]["recall"], .5)
        self.assertEqual(occupancy["possible_blockage"]["false_positive"], 1)
        self.assertIsNone(occupancy["possible_blockage"]["recall"])
        states = report["tactile_state"]["per_class"]
        self.assertEqual(states["turning"]["false_negative"], 1)
        self.assertIsNone(states["turning"]["precision"])

    def test_rejects_missing_prediction(self):
        with self.assertRaisesRegex(ValueError, "frame 2"):
            evaluate({}, [{"frame": "2"}])
