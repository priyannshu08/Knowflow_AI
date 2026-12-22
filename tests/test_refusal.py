import tempfile
import unittest
from pathlib import Path

from src.config import Settings
from src.evidence import EvidenceGate


class EvidenceTests(unittest.TestCase):
    def test_rrf_does_not_control_gate(self) -> None:
        gate = EvidenceGate(Settings(dense_threshold=0.7))
        self.assertFalse(gate.check("question", [{"content": "question", "dense_similarity": 0.2, "rrf_score": 100}]).sufficient)
        self.assertTrue(gate.check("question", [{"content": "question", "dense_similarity": 0.9, "rrf_score": 0}]).sufficient)

    def test_reranker_and_dense_must_pass_on_same_chunk(self) -> None:
        gate = EvidenceGate(Settings(dense_threshold=0.7, use_reranker=True, reranker_threshold=2))
        chunks = [{"content": "A", "dense_similarity": 0.9, "reranker_score": 0},
                  {"content": "B", "dense_similarity": 0.1, "reranker_score": 5}]
        self.assertFalse(gate.check("question", chunks).sufficient)

    def test_uncalibrated_refuses(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            gate = EvidenceGate(Settings(root=Path(temporary), dense_threshold=None))
            self.assertFalse(gate.check("question", [{"content": "A", "dense_similarity": 0.99}]).sufficient)