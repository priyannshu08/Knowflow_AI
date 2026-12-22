import unittest

from eval.calibrate import error_counts, select_threshold


class CalibrationTests(unittest.TestCase):
    def test_threshold_uses_labels_and_separate_score_scale(self) -> None:
        rows = [{"answerable": True, "score": 4.0}, {"answerable": False, "score": -2.0}]
        threshold = select_threshold(rows, "score")
        self.assertEqual(threshold, 4.0)
        self.assertEqual(error_counts(rows, "score", threshold)["false_accepts"], 0)