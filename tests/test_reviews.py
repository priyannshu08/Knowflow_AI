import unittest

from eval.score_reviews import reviewed_score
from src.generator import REFUSAL


class ReviewTests(unittest.TestCase):
    def setUp(self) -> None:
        self.row = {"model_only": "raw", "full_system": REFUSAL, "context": []}
        self.review = {"output": "raw", "full_system_output": REFUSAL, "context": [],
                       "human_groundedness": 0.5, "human_groundedness_full_system": 1,
                       "reviewer": "fixture", "notes": "Fixture review, not benchmark evidence"}

    def test_refusals_do_not_inflate_groundedness(self) -> None:
        self.assertEqual(reviewed_score(self.review, self.row, "model_only"), 0.5)
        self.assertIsNone(reviewed_score(self.review, self.row, "full_system"))

    def test_stale_context_is_rejected(self) -> None:
        self.review["context"] = [{"content": "changed"}]
        with self.assertRaises(ValueError):
            reviewed_score(self.review, self.row, "model_only")

    def test_boolean_is_not_a_human_score(self) -> None:
        self.review["human_groundedness"] = True
        with self.assertRaises(ValueError):
            reviewed_score(self.review, self.row, "model_only")