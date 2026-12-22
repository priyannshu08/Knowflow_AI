import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from src.generator import REFUSAL, LocalGenerator, select_evidence_answer, validate_response
from src.models import BASE_FILENAME, download_model


class GroundedSelectionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.chunk = {"page_title": "Dependencies", "section": "Declare", "section_url": "https://fastapi.tiangolo.com/tutorial/dependencies/#declare",
                      "content": "Use this complete example to declare a value.\n\n```python\nvalue = 42\n```"}
        self.generator = LocalGenerator()
        self.generator.model = MagicMock()
        self.generator.model.tokenize.return_value = [1] * 10
        self.generator.model.create_chat_completion.side_effect = [
            {"choices": [{"message": {"content": "1"}, "finish_reason": "stop"}]},
            {"choices": [{"message": {"content": "yes"}, "finish_reason": "stop"}]}]

    def test_selected_answer_preserves_exact_source(self) -> None:
        answer = self.generator.select_grounded_answer("How do I declare a value?", [self.chunk])
        self.assertEqual(answer, select_evidence_answer(self.chunk))
        self.assertEqual(validate_response(answer, [self.chunk]), (True, "extractive_support_verified"))
        options = self.generator.model.create_chat_completion.call_args_list[0].kwargs
        self.assertEqual(options["max_tokens"], 16)
        self.assertIn("grammar", options)
        self.assertEqual(self.generator.model.create_chat_completion.call_count, 2)

    def test_selection_rejects_refusal_invalid_and_unfinished_output(self) -> None:
        self.generator.model.create_chat_completion.side_effect = None
        for choice, finish in [("0", "stop"), ("9", "stop"), ("01", "stop"), ("1 extra", "stop"),
                               ("1", "length"), (None, "stop")]:
            with self.subTest(choice=choice, finish=finish):
                self.generator.model.create_chat_completion.return_value = {
                    "choices": [{"message": {"content": choice}, "finish_reason": finish}]}
                self.assertEqual(self.generator.select_grounded_answer("How do I declare a value?", [self.chunk]), REFUSAL)

    def test_relevance_verification_fails_closed(self) -> None:
        for verdict, finish in [("no", "stop"), ("maybe", "stop"), ("yes", "length"), (None, "stop")]:
            with self.subTest(verdict=verdict, finish=finish):
                self.generator.model.create_chat_completion.side_effect = [
                    {"choices": [{"message": {"content": "1"}, "finish_reason": "stop"}]},
                    {"choices": [{"message": {"content": verdict}, "finish_reason": finish}]}]
                self.assertEqual(self.generator.select_grounded_answer("How do I declare a value?", [self.chunk]), REFUSAL)

    def test_no_candidate_does_not_load_model(self) -> None:
        generator = LocalGenerator()
        with patch.object(generator, "load") as load:
            self.assertEqual(generator.select_grounded_answer("Question", []), REFUSAL)
            load.assert_not_called()

    def test_oversized_candidate_refuses_without_inference(self) -> None:
        self.generator.model.tokenize.return_value = [1] * 4096
        self.assertEqual(self.generator.select_grounded_answer("How do I declare a value?", [self.chunk]), REFUSAL)
        self.generator.model.create_chat_completion.assert_not_called()

    def test_whole_candidate_skipped_when_too_large(self) -> None:
        oversized = {**self.chunk, "content": self.chunk["content"].replace("value = 42", "value = '" + "x" * 5000 + "'")}
        self.generator.model.tokenize.side_effect = lambda content: list(content)
        answer = self.generator.select_grounded_answer("How do I declare a value?", [oversized, self.chunk])
        self.assertEqual(answer, select_evidence_answer(self.chunk))
        prompt = self.generator.model.create_chat_completion.call_args.kwargs["messages"][-1]["content"]
        self.assertNotIn("x" * 5000, prompt)

    def test_fragment_without_required_import_is_not_a_candidate(self) -> None:
        incomplete = {**self.chunk, "content": self.chunk["content"].replace("value = 42", "value = MissingClass()")}
        self.assertEqual(self.generator.select_grounded_answer("Question", [incomplete]), REFUSAL)
        self.generator.model.create_chat_completion.assert_not_called()

    def test_explicit_library_or_identifier_must_occur_in_excerpt(self) -> None:
        for question in ["How do I use Pydantic?", "How do I set `missing`?", "How do I enable missing_option?"]:
            with self.subTest(question=question):
                self.assertEqual(self.generator.select_grounded_answer(question, [self.chunk]), REFUSAL)
        self.generator.model.create_chat_completion.assert_not_called()


class ModelDownloadTests(unittest.TestCase):
    def test_download_does_not_use_local_directory_helper(self) -> None:
        with tempfile.TemporaryDirectory() as temporary, patch.dict(os.environ, {}, clear=True):
            root = Path(temporary)
            cached = root / "cached.gguf"
            cached.write_bytes(b"GGUF fixture")
            info = SimpleNamespace(sha="fixture-revision", siblings=[SimpleNamespace(rfilename=BASE_FILENAME, lfs=None)])
            with patch("src.models.ROOT", root), patch("huggingface_hub.HfApi") as api, patch("huggingface_hub.hf_hub_download", return_value=str(cached)) as download:
                api.return_value.model_info.return_value = info
                result = download_model()
                self.assertEqual(result.read_bytes(), b"GGUF fixture")
                self.assertNotIn("local_dir", download.call_args.kwargs)
                self.assertEqual(list(root.rglob(".gitignore")), [])