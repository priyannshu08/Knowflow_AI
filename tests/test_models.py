import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from src.generator import (REFUSAL, LocalGenerator, focused_excerpt, section_candidate, select_evidence_answer, validate_excerpt,
                           validate_explanation, validate_response)
from src.models import BASE_FILENAME, download_model


class GroundedSelectionTests(unittest.TestCase):
    def test_focused_excerpt_uses_only_visible_matching_prose(self) -> None:
        prose = "The connection timeout limits the time spent establishing a connection."
        chunk = {**self.chunk, "section": "Connection timeout", "content": prose}
        question = "What does the connection timeout limit?"
        candidate = focused_excerpt(question, chunk)
        self.assertIsNotNone(candidate)
        if candidate:
            self.assertIn(prose, candidate[1])
            self.assertTrue(candidate[1].endswith(chunk["section_url"]))
        for content in ("```text\n" + prose, "~~~\n" + prose + "\n~~~", prose + " <img src=x>."):
            self.assertIsNone(focused_excerpt(question, {**chunk, "content": content}))
        self.assertIsNone(focused_excerpt(question, {**chunk, "section": "Authentication"}))

    def setUp(self) -> None:
        self.chunk = {"page_title": "Dependencies", "section": "Declare", "section_url": "https://fastapi.tiangolo.com/tutorial/dependencies/#declare",
                      "content": "Use this complete example to declare a value.\n\n```python\nvalue = 42\n```"}
        self.generator = LocalGenerator()
        self.generator.model = MagicMock()
        self.generator.model.tokenize.return_value = [1] * 10
        self.generator.model.create_chat_completion.side_effect = [
            {"choices": [{"message": {"content": "1"}, "finish_reason": "stop"}]},
            {"choices": [{"message": {"content": "yes"}, "finish_reason": "stop"}]}]

    def test_section_quotes_literal_command_not_terminal_output(self) -> None:
        question = "How do I launch the client with debug logging?"
        intro = "Launch the client with debug logging enabled.\n\n"
        source = {**self.chunk, "content": intro + "```console\n$ client --debug\nRunning...\n```"}
        answer = section_candidate(question, source, snippets_only=True)
        self.assertIsNotNone(answer)
        assert answer is not None
        self.assertIn("```console\n$ client --debug\n```", answer)
        self.assertNotIn("Running...", answer)
        self.assertIn(source["section_url"], answer)
        for block in ("$ client --debug \\", "$ client --debug\n$ client --stop", "client --debug"):
            self.assertIsNone(section_candidate(question, {**source, "content": intro + f"```console\n{block}\n```"}))

    def test_only_complete_configuration_is_eligible(self) -> None:
        for kind, block in (("toml", "[client]\ntimeout = 5"), ("json", '{"client": {"timeout": 5}}')):
            intro = "Configure the client timeout in the configuration file."
            question = f"How do I configure the client timeout in {kind}?"
            chunk = {**self.chunk, "content": f"{intro}\n\n```{kind}\n{block}\n```"}
            answer = section_candidate(question, chunk)
            self.assertIsNotNone(answer)
            assert answer is not None
            self.assertIn(block, answer)
            self.assertIsNone(section_candidate(question, {**chunk, "content": chunk["content"].replace(block, block[:-1])}))

    def test_explanation_uses_only_original_code_and_citation(self) -> None:
        question = "How do I declare a value?"
        self.generator.model.create_chat_completion.side_effect = [
            {"choices": [{"message": {"content": "Declare the value as 42."}, "finish_reason": "stop"}]},
            {"choices": [{"message": {"content": "yes"}, "finish_reason": "stop"}]}]
        answer = self.generator.grounded_explanation(question, [self.chunk], 96)
        self.assertIn("```python\nvalue = 42\n```", answer)
        self.assertTrue(validate_explanation(question, answer, [self.chunk])[0])
        self.assertFalse(validate_response(answer, [self.chunk])[0])
        for modified in (answer.replace("#declare", "#other"), answer.replace("value = 42", "value = 41")):
            self.assertFalse(validate_explanation(question, modified, [self.chunk])[0])

    def test_explanation_rejects_invented_details_and_incomplete_verdicts(self) -> None:
        for summary, verdict, finish in [("Declare the value as 100.", "yes", "stop"),
                                         ("Declare the value with `missing()`.", "yes", "stop"),
                                         ("Declare the value as 42.", "no", "stop"),
                                         ("Declare the value as 42.", "yes", "length")]:
            self.generator.model.create_chat_completion.side_effect = [
                {"choices": [{"message": {"content": summary}, "finish_reason": "stop"}]},
                {"choices": [{"message": {"content": verdict}, "finish_reason": finish}]}]
            self.assertEqual(self.generator.grounded_explanation("How do I declare a value?", [self.chunk], 96),
                             REFUSAL)

    def test_single_example_does_not_explain_multiple_values(self) -> None:
        self.generator.model.create_chat_completion.return_value = {
            "choices": [{"message": {"content": "Declare the value as 42."}, "finish_reason": "stop"}]}
        self.generator.model.create_chat_completion.side_effect = None
        self.assertEqual(self.generator.grounded_explanation("How do I declare several values?", [self.chunk], 96),
                         REFUSAL)
        self.assertEqual(self.generator.model.create_chat_completion.call_count, 1)

    def test_fallback_recovers_verified_explanation_after_code(self) -> None:
        question = "How do I instantiate a client?"
        prose = "The client variable holds an instance of the `Client` class."
        code = "from httpx import Client\nclient = Client()"
        chunk = {**self.chunk, "content": f"```python\n{code}\n```\n\n{prose}"}
        self.assertIsNone(select_evidence_answer(chunk))
        for verdict in ("no", "yes"):
            self.generator.model.create_chat_completion.side_effect = [
                {"choices": [{"message": {"content": "Use `MissingClient()` for this operation."}, "finish_reason": "stop"}]},
                {"choices": [{"message": {"content": verdict}, "finish_reason": "stop"}]}]
            answer = self.generator.grounded_explanation(question, [chunk], 96)
            if verdict == "no":
                self.assertEqual(answer, REFUSAL)
            else:
                self.assertIn(prose, answer)
                self.assertNotIn("MissingClient", answer)
                self.assertEqual(validate_explanation(question, answer, [chunk]), (True, "extractive_support_verified"))
                self.assertTrue(validate_response(answer, [chunk])[0])

    def test_source_ranking_prefers_demonstrated_call_over_mention(self) -> None:
        other = {**self.chunk, "content": "A client can decode values.\n\n```python\nvalue = 42\n```"}
        source = {**self.chunk, "content": "Decode a value from bytes.\n\n```python\nvalue = b'42'.decode()\n```",
                  "section_url": "https://example.org/#decode", "section": "Decode"}
        self.generator.model.create_chat_completion.side_effect = [
            {"choices": [{"message": {"content": "Decode a value from bytes."}, "finish_reason": "stop"}]},
            {"choices": [{"message": {"content": "yes"}, "finish_reason": "stop"}]}]
        answer = self.generator.grounded_explanation("How do I decode a value?", [other, source], 96)
        self.assertIn(source["section_url"], answer)
        self.assertNotIn(other["section_url"], answer)

    def test_selected_answer_preserves_exact_source(self) -> None:
        answer = self.generator.select_grounded_answer("How do I declare a value?", [self.chunk])
        self.assertEqual(answer, select_evidence_answer(self.chunk))
        self.assertEqual(validate_response(answer, [self.chunk]), (True, "extractive_support_verified"))
        options = self.generator.model.create_chat_completion.call_args_list[0].kwargs
        self.assertEqual(options["max_tokens"], 16)
        self.assertIn("grammar", options)
        self.assertEqual(self.generator.model.create_chat_completion.call_count, 2)

    def test_conceptual_paragraph_requires_exact_source_and_independent_check(self) -> None:
        question = "What is a dependency?"
        prose = "A dependency is a callable that supplies a value to another function."
        chunk = {**self.chunk, "passage_score": 3.0, "content": "## Declare\n\n" + prose}
        answer = self.generator.select_grounded_answer(question, [chunk])
        self.assertIn(prose, answer)
        self.assertNotIn("**Code Example**", answer)
        self.assertNotIn(chunk["section_url"], str(self.generator.model.create_chat_completion.call_args))
        self.assertTrue(validate_excerpt(question, answer, [chunk])[0])
        self.assertFalse(validate_excerpt(question, answer.replace("callable", "class"), [chunk])[0])
        self.assertFalse(validate_excerpt(question, answer.replace("#declare", "#other"), [chunk])[0])
        self.assertFalse(validate_excerpt("Show a code example", answer, [chunk])[0])
        self.assertFalse(validate_response(answer, [chunk])[0])

    def test_prose_cannot_replace_code_or_come_from_a_fence(self) -> None:
        prose = "A dependency is a callable that supplies a value to another function."
        chunk = {**self.chunk, "passage_score": 3.0, "content": prose}
        for question in ("How do I declare a dependency?", "What code implements a dependency?"):
            self.assertEqual(self.generator.select_grounded_answer(question, [chunk]), REFUSAL)
        for fence in ("```", "~~~"):
            fenced = {**chunk, "content": f"{fence}text\n\n{prose}\n\n{fence}"}
            self.assertEqual(self.generator.select_grounded_answer("What is a dependency?", [fenced]), REFUSAL)
        self.generator.model.create_chat_completion.assert_not_called()

    def test_conceptual_evidence_preserves_adjacent_paragraphs_only(self) -> None:
        text = "A proxy forwards requests.\n\nIt also returns responses to the caller."
        chunk = {**self.chunk, "passage_score": 1.0, "content": text}
        question = "What is a proxy?"
        answer = self.generator.select_grounded_answer(question, [chunk])
        self.assertIn(text, answer)
        separated = {**chunk, "content": text.replace("\n\n", "\n\n### Another topic\n\n")}
        self.assertFalse(validate_excerpt(question, answer, [separated])[0])

    def test_rank_later_example_once_across_overlapping_chunks(self) -> None:
        later = {**self.chunk, "content": "Declare a timeout value for the client.\n\n```python\ntimeout = 10\n```"}
        combined = {**self.chunk, "content": self.chunk["content"] + "\n\n" + later["content"]}
        answer = self.generator.select_grounded_answer("How do I declare a timeout value?", [combined, later])
        self.assertEqual(answer, select_evidence_answer(later))
        prompt = self.generator.model.create_chat_completion.call_args_list[0].kwargs["messages"][-1]["content"]
        self.assertEqual(len(json.loads(prompt)["candidates"]), 2)

    def test_reject_opposite_direction_and_unsupported_comparison(self) -> None:
        chunk = {**self.chunk, "content": "Set the session cookie on the response.\n\n```python\n"
                 "from fastapi import Response\nresponse = Response()\nresponse.set_cookie('session', 'abc')\n```"}
        self.assertIsNotNone(select_evidence_answer(chunk))
        for question in ("How do I read the session cookie?", "How do I compare cookies and headers?"):
            self.assertEqual(self.generator.select_grounded_answer(question, [chunk]), REFUSAL)
        self.generator.model.create_chat_completion.assert_not_called()
        self.assertEqual(self.generator.select_grounded_answer("How do I set a session cookie?", [chunk]),
                         select_evidence_answer(chunk))

    def test_identifier_in_url_alone_is_not_evidence(self) -> None:
        chunk = {**self.chunk, "section_url": self.chunk["section_url"] + "-extra_option"}
        self.assertEqual(self.generator.select_grounded_answer("How do I declare `extra_option`?", [chunk]), REFUSAL)
        self.generator.model.create_chat_completion.assert_not_called()

    def test_explicit_type_requires_matching_evidence(self) -> None:
        chunk = {**self.chunk, "content": self.chunk["content"].replace("value = 42", "value: int = 42")}
        self.assertEqual(self.generator.select_grounded_answer("How do I declare a boolean value?", [chunk]), REFUSAL)
        self.generator.model.create_chat_completion.assert_not_called()
        self.assertEqual(self.generator.select_grounded_answer("How do I declare an integer value?", [chunk]),
                         select_evidence_answer(chunk))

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