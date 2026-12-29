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
    def test_rejected_example_is_not_reused_with_different_prose(self) -> None:
        settings = Settings(use_passage_ranking=True, use_hierarchical_retrieval=True)
        source = {"chunk_id": "a", "section_url": "https://example.org/#timeout", "page_title": "Guide",
                  "section": "Client timeout", "dense_similarity": 0.9, "passage_score": 4.0,
                  "content": "Configure the client timeout using this example.\n\n```python\ntimeout = 5\n```"}
        retriever = Mock()
        retriever.retrieve_passages.return_value = [source]
        retriever.retrieve_siblings.return_value = [{**source, "chunk_id": "b"}]
        retriever.paragraph_scores.return_value = [0.84, 0.84]
        generator = Mock(active_model="mock")
        generator.verify_paragraph.return_value = False
        pipe = RAGPipeline(retriever, generator, settings, answer_mode="extractive")
        result = pipe.answer("How do I configure the client timeout?")
        generator.verify_paragraph.assert_called_once()
        generator.select_grounded_answer.assert_not_called()
        self.assertEqual(result["answer"], REFUSAL)
        self.assertEqual(result["retrieved_sources"], [source])

    def test_paragraph_recovery_rechecks_previously_supplied_text(self) -> None:
        settings = Settings(use_passage_ranking=True, use_hierarchical_retrieval=True, dense_threshold=None)
        retriever = Mock()
        source = {"chunk_id": "a", "section_url": "https://example.org/#clients", "page_title": "Guide",
                  "section": "Clients", "content": "The client_timeout option limits how long client requests can run.",
                  "dense_similarity": 0.71, "passage_score": 1.5}
        retriever.retrieve_passages.return_value = [source]
        retriever.retrieve_siblings.return_value = []
        retriever.paragraph_scores.return_value = [0.84]
        generator = Mock(active_model="mock")
        pipe = RAGPipeline(retriever, generator, settings, answer_mode="extractive")
        pipe.gate.dense_threshold = 0.8
        question = "What does client_timeout do to requests?"
        generator.verify_paragraph.return_value = False
        self.assertEqual(pipe.answer(question)["answer"], REFUSAL)
        generator.verify_paragraph.return_value = True
        result = pipe.answer(question)
        self.assertIn(source["content"], result["answer"])
        self.assertEqual(result["validation_reason"], "focused_excerpt")
        self.assertEqual(result["context_sources"], [source])
        generator.select_grounded_answer.assert_not_called()
        self.assertEqual(result["retrieved_sources"], [source])
        self.assertEqual(result["gate"]["paragraph_similarity"], 0.84)
        self.assertEqual(pipe.answer("What does fake_timeout do to requests?")["answer"], REFUSAL)
        self.assertEqual(generator.verify_paragraph.call_count, 2)

    def test_hierarchical_fallback_requires_new_evidence_and_verification(self) -> None:
        settings = Settings(use_hierarchical_retrieval=True, use_passage_ranking=True, dense_threshold=0.8)
        generator = Mock(active_model="MOCK")
        generator.select_grounded_answer.return_value = REFUSAL
        seed = {"chunk_id": "1", "content": "Introduction", "page_title": "Client", "section": "Intro",
                "section_url": "https://example.org/client", "dense_similarity": 0.9, "passage_score": 1}
        sibling = {**seed, "chunk_id": "2", "section_url": "https://example.org/client#timeout",
                   "content": "Configure the client timeout using the following example.\n\n```python\ntimeout = 5\n```"}
        retriever = Mock()
        retriever.retrieve_passages.return_value = [seed]
        retriever.retrieve_siblings.return_value = [{**sibling, "dense_similarity": 0.3}]
        pipe = RAGPipeline(retriever, generator, settings, answer_mode="extractive")
        question = "How do I configure the client timeout?"
        self.assertEqual(pipe.answer(question)["answer"], REFUSAL)
        generator.verify_excerpt.assert_not_called()
        retriever.retrieve_siblings.return_value = [sibling]
        generator.verify_excerpt.return_value = False
        self.assertEqual(pipe.answer(question)["answer"], REFUSAL)
        generator.verify_excerpt.return_value = True
        result = pipe.answer(question)
        self.assertIn(sibling["section_url"], result["answer"])
        self.assertEqual(result["context_sources"], [sibling])
        self.assertEqual(result["retrieved_sources"], [seed, sibling])
        retriever.retrieve_siblings.reset_mock()
        self.assertEqual(pipe.answer(question, retrieved=[seed])["answer"], REFUSAL)
        retriever.retrieve_siblings.assert_not_called()

    def test_fallback_only_on_exact_refusal_with_individually_gated_sources(self) -> None:
        settings = Settings(use_passage_ranking=True, use_grounded_fallback=True, dense_threshold=0.8)
        generator = Mock(active_model="MOCK")
        generator.select_grounded_answer.return_value = REFUSAL
        generator.grounded_explanation.return_value = REFUSAL
        pipeline = RAGPipeline(retriever=object(), generator=generator, settings=settings, answer_mode="extractive")
        source = {"content": "The client sends requests.", "page_title": "Client", "section": "Usage",
                  "section_url": "https://example.org/client", "dense_similarity": 0.9, "passage_score": 2}
        weak = {**source, "dense_similarity": 0.2}
        question = "What is a client?"
        pipeline.answer(question, retrieved=[weak])
        pipeline.answer(question, retrieved=[source], gate_enabled=False)
        generator.grounded_explanation.assert_not_called()
        pipeline.answer(question, retrieved=[weak, source])
        generator.grounded_explanation.assert_called_once_with(question, [source], settings.max_tokens)
        generator.select_grounded_answer.return_value = "Invalid text"
        self.assertEqual(pipeline.answer(question, retrieved=[source])["answer"], REFUSAL)
        self.assertEqual(generator.grounded_explanation.call_count, 1)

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

    def test_extractive_ranks_larger_pool_before_context_gate(self) -> None:
        generator = Mock(active_model="MOCK", select_grounded_answer=Mock(return_value=REFUSAL))
        retriever = Mock()
        chunk = {"content": "A complete example", "page_title": "Guide", "section": "Other",
                 "section_url": "https://example.org/guide", "dense_similarity": 0.9, "rrf_score": 0.03}
        weak = {**chunk, "section": "Timeouts", "dense_similarity": 0.6}
        relevant = {**chunk, "section": "Client timeouts", "rrf_score": 0.029}
        retriever.retrieve_top_k.return_value = [chunk, weak, relevant]
        pipeline = RAGPipeline(retriever=retriever, generator=generator, answer_mode="extractive",
                               settings=Settings(top_k=2, dense_threshold=0.8, use_reranker=False,
                                                 use_section_ranking=True))
        result = pipeline.answer("Client timeouts")
        self.assertEqual(result["retrieved_sources"], [relevant, weak])
        generator.select_grounded_answer.assert_called_once_with("Client timeouts", [relevant, weak])

    def test_default_extractive_preserves_retrieval_order(self) -> None:
        retriever = Mock()
        retriever.retrieve_top_k.return_value = []
        pipeline = RAGPipeline(retriever=retriever, generator=Mock(), answer_mode="extractive",
                               settings=Settings(top_k=5, use_section_ranking=False))
        pipeline.answer("Client timeouts")
        retriever.retrieve_top_k.assert_called_once_with("Client timeouts", 5)

    def test_passage_mode_keeps_dense_gate_and_does_not_use_default_retrieval(self) -> None:
        retriever = Mock()
        retriever.retrieve_passages.return_value = [
            {"section_url": "https://example.org/", "page_title": "Guide", "section": "Client",
             "content": "A client sends requests to the server.", "passage_score": 10, "dense_similarity": 0.1}]
        generator = Mock()
        pipeline = RAGPipeline(retriever=retriever, generator=generator, answer_mode="extractive",
                               settings=Settings(use_passage_ranking=True, dense_threshold=0.8))
        self.assertEqual(pipeline.answer("What is a client?")["answer"], REFUSAL)
        retriever.retrieve_top_k.assert_not_called()
        generator.select_grounded_answer.assert_not_called()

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