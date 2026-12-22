import unittest
from unittest.mock import Mock

from src.config import Settings
from src.generator import REFUSAL
from src.rag_pipeline import RAGPipeline


class MockGenerator:
    active_model = "MOCK, not real inference"
    calls = 0

    def generate(self, messages: list[dict[str, str]], max_tokens: int) -> str:
        self.calls += 1
        return REFUSAL


class PipelineTests(unittest.TestCase):
    def test_extractive_mode_uses_selector_only_after_gate_passes(self) -> None:
        generator = Mock(active_model="MOCK", select_grounded_answer=Mock(return_value=REFUSAL))
        pipeline = RAGPipeline(retriever=object(), generator=generator, settings=Settings(dense_threshold=0.8),
                               answer_mode="extractive")
        chunk = {"content": "A complete example", "page_title": "Title", "section": "Section",
                 "section_url": "https://fastapi.tiangolo.com/example/", "dense_similarity": 0.9}
        result = pipeline.answer("Question", retrieved=[chunk])
        self.assertEqual(result["answer_mode"], "extractive")
        generator.select_grounded_answer.assert_called_once_with("Question", [chunk])
        generator.generate.assert_not_called()
        pipeline.answer("Question", retrieved=[])
        self.assertEqual(generator.select_grounded_answer.call_count, 1)

    def test_extractive_mode_still_validates_selected_answer(self) -> None:
        generator = Mock(active_model="MOCK", select_grounded_answer=Mock(return_value="Invented answer"))
        pipeline = RAGPipeline(retriever=object(), generator=generator, settings=Settings(dense_threshold=0.8),
                               answer_mode="extractive")
        result = pipeline.answer("Question", gate_enabled=False, retrieved=[])
        self.assertEqual(result["answer"], REFUSAL)
        self.assertFalse(result["validation_passed"])

    def test_unknown_answer_mode_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RAGPipeline(retriever=object(), generator=object(), answer_mode="unknown")

    def test_gate_off_records_gate_and_runs_generator(self) -> None:
        generator = MockGenerator()
        pipeline = RAGPipeline(retriever=object(), generator=generator, settings=Settings(dense_threshold=0.8))
        result = pipeline.answer("Question", gate_enabled=False, retrieved=[])
        self.assertFalse(result["gate"]["sufficient"])
        self.assertEqual(generator.calls, 1)
        pipeline.answer("Question", gate_enabled=True, retrieved=[])
        self.assertEqual(generator.calls, 1)