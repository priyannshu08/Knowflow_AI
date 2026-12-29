import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from eval.integrity import verify
from eval.run_eval import metrics, run


class EvaluationTests(unittest.TestCase):
    def test_citation_scoring_uses_only_one_source_field_outside_code(self) -> None:
        url = "https://example.org/#guide"
        row = {"status": "ok", "question": {"answerable": True, "expected_section_url": url}}
        example = '```python\norigin = "https://localhost"\n```\n'
        source = "**Source**\n\nGuide\n" + url
        result = metrics([{**row, "answer": example + source}], "answer", False)
        self.assertEqual(result["citation_correctness"], 1)
        self.assertEqual(result["legacy_all_url_correctness"], 0)
        for text in (url, f"```text\n{source}\n```", source + "\n" + source,
                     source + "\nhttps://example.org/#other", "```text\n" + source):
            self.assertEqual(metrics([{**row, "answer": text}], "answer", False)["citation_correctness"], 0)

    def test_extractive_evaluation_isolated_and_resumable(self) -> None:
        question = {"id": "fixture", "question": "How does the fixture work?", "answerable": True,
                    "expected_source_page": "https://example.com", "expected_section_url": "https://example.com/#fixture"}
        chunk = {"content": "Fixture evidence", "page_title": "Fixture", "section": "Fixture",
                 "section_url": question["expected_section_url"], "source_url": question["expected_source_page"]}
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "eval").mkdir()
            (root / "eval/eval_questions.json").write_text(json.dumps([question]), encoding="utf-8")
            model = Mock()
            model.generate.return_value = "Generated fixture response"
            model.select_grounded_answer.return_value = "Selected fixture response"
            retriever = Mock(fingerprint="fixture-index")
            retriever.retrieve_top_k.return_value = [chunk]
            decision = Mock(sufficient=False)
            decision.to_dict.return_value = {"sufficient": False}
            gate = Mock()
            gate.check.return_value = decision
            settings = SimpleNamespace(use_reranker=False, top_k=5)
            with patch("eval.run_eval.ROOT", root), patch("eval.run_eval.load_settings", return_value=settings), patch("eval.run_eval.HybridRetriever", return_value=retriever), patch("eval.run_eval.EvidenceGate", return_value=gate), patch("eval.run_eval.model_for", return_value=(model, "fixture-model")), patch("eval.run_eval.validate_response", return_value=(True, "valid")):
                run(1, 256, ["base_rag"])
                original = {path: path.read_bytes() for path in (root / "eval").rglob("*") if path.is_file()}
                report = run(1, 256, ["base_rag"], answer_mode="extractive")
                run(1, 256, ["base_rag"], answer_mode="extractive")
            model.generate.assert_called_once()
            model.select_grounded_answer.assert_called_once_with(question["question"], [chunk])
            self.assertTrue(all(path.read_bytes() == content for path, content in original.items()))
            self.assertEqual(report["answer_mode"], "extractive")
            self.assertIsNone(report["max_tokens"])
            self.assertEqual(report["views"]["model_only"]["base_rag"]["answer_coverage"], 1)
            self.assertEqual(report["views"]["full_system"]["base_rag"]["answer_coverage"], 0)
            self.assertTrue((root / "eval/results_smoke_extractive.md").is_file())
            self.assertTrue((root / "eval/human_review_smoke_extractive.jsonl").is_file())
            self.assertTrue((root / "eval/cache/base_rag_extractive_intermediate.json").is_file())

    def test_extractive_evaluation_rejects_other_configurations(self) -> None:
        for names in (["base"], ["api_rag"], ["finetuned_rag"], ["base_rag", "api_rag"]):
            with self.subTest(names=names), self.assertRaisesRegex(ValueError, "only the base_rag"):
                run(None, 256, names, answer_mode="extractive")

    def test_real_benchmark_metadata_and_leakage(self) -> None:
        self.assertEqual(verify()["questions"], 50)

    def test_missing_denominators_are_not_zero_scores(self) -> None:
        result = metrics([], "model_only", True)
        self.assertIsNone(result["correct_refusal_rate"])
        self.assertIsNone(result["citation_correctness"])