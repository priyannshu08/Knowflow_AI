import tempfile
import unittest
from pathlib import Path

from src.config import Settings
from src.evidence import EvidenceGate


class EvidenceTests(unittest.TestCase):
    def test_recovery_recognizes_only_explicit_compound_identifiers(self) -> None:
        question = "What does client_timeout do to requests?"
        self.assertTrue(EvidenceGate.recovery_supported(question, "The client_timeout limits requests."))
        self.assertFalse(EvidenceGate.recovery_supported(question, "The client timeout limits requests."))
        self.assertFalse(EvidenceGate.recovery_supported(question, "The client_timeout_override limits requests."))

    def test_paragraph_gate_requires_calibration_and_joint_strength(self) -> None:
        gate = EvidenceGate(Settings(use_passage_ranking=True, use_hierarchical_retrieval=True))
        gate.dense_threshold = 0.8
        source = {"content": "Timeouts", "dense_similarity": 0.71, "passage_score": 1.5}
        self.assertTrue(gate.check_paragraph("Timeouts", source, "Timeouts", 0.85).sufficient)
        self.assertFalse(gate.check_paragraph("Timeouts", source, "Timeouts", 0.5).sufficient)
        weak = {**source, "dense_similarity": 0.3}
        self.assertFalse(gate.check_paragraph("Timeouts", weak, "Timeouts", 0.95).sufficient)
        gate.dense_threshold = None
        self.assertFalse(gate.check_paragraph("Timeouts", source, "Timeouts", 0.95).sufficient)

    def test_passage_recovery_requires_joint_scores_and_literal_options(self) -> None:
        gate = EvidenceGate(Settings(use_passage_ranking=True, dense_threshold=None))
        gate.dense_threshold = 0.8
        source = {"dense_similarity": 0.71, "passage_score": 4.0, "content": "Use client_timeout."}
        question = "How do I set client_timeout?"
        self.assertEqual(gate.recovery_sources(question, [source]), [source])
        self.assertEqual(gate.recovery_sources("How do I set invalid_option?", [source]), [])
        self.assertEqual(gate.recovery_sources(question, [{**source, "dense_similarity": 0.4},
                                                           {**source, "passage_score": 1.0}]), [])
        override = EvidenceGate(Settings(use_passage_ranking=True, dense_threshold=0.8))
        self.assertEqual(override.recovery_sources(question, [source]), [])

    def test_recovery_requires_prose_not_code_or_citation_matches(self) -> None:
        question = "How do I configure client timeouts?"
        self.assertTrue(EvidenceGate.recovery_supported(question, "**Answer**\nSet client timeouts here."))
        self.assertFalse(EvidenceGate.recovery_supported(
            question, "**Answer**\nUse client_timeouts.\n**Code Example**\nconfigure client timeouts"))
        self.assertFalse(EvidenceGate.recovery_supported(
            question, "**Answer**\nAn unrelated topic.\n**Source**\nConfigure client timeouts"))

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