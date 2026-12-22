import json
import os
import unittest
import tempfile
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from src.generator import REFUSAL, select_evidence_answers
from src.api_client import request_token_bound
from src.utils import read_jsonl, write_json, write_jsonl
from training.generate_dataset import (answer_quality_issues, generate, generation_candidates, generation_plan, make_record, near_duplicate,
                                       QUESTION_BATCH_SCHEMA, parse_batch, pilot_token_bound, prepare_answer_request,
                                       prepare_question_batch, prepare_evidence_question_batch, select_evidence_answer,
                                       python_example_issues, save_splits, write_review_sheet)
from training.generate_dataset import (TASK_BATCH_SCHEMA, TASK_MAX_TOKENS, code_family_groups, parse_task_batch,
                                       prepare_task_question_batch, task_generation_candidates)


@contextmanager
def generation_fixture():
    with tempfile.TemporaryDirectory() as temporary, ExitStack() as stack:
        root = Path(temporary)
        processed = root / "data/processed"
        code = 'from fastapi import FastAPI\napp = FastAPI()\n@app.get("/")\ndef root():\n    return {"hello": "world"}'
        chunk = {"chunk_id": "fixture", "page_title": "Fixture", "section": "Greeting",
                 "section_url": "https://example.test/#greeting", "source_url": "https://example.test/",
                 "content": f'Return a greeting using this route.\n\n```python\n{code}\n```'}
        answer = (f'**Answer**\n\nReturn a greeting using this route.\n\n**Code Example**\n\n```python\n{code}\n```\n\n'
                  '**Source**\n\nFixture Greeting https://example.test/#greeting')
        retriever = MagicMock(chunks=[chunk], fingerprint="fixture-corpus")
        retriever.retrieve_top_k.return_value = [dict(chunk) for _ in range(5)]
        client = MagicMock(maximum_request_tokens=7600, model="fixture-model")
        client.generate.side_effect = [json.dumps({"questions": [{"question": "How can I return a greeting?", "answerable": True}]}), answer]
        stack.enter_context(patch.dict(os.environ, {"GROQ_API_KEY": "test-placeholder", "API_PROVIDER": "groq"}, clear=True))
        stack.enter_context(patch("training.generate_dataset.ROOT", root))
        stack.enter_context(patch("training.generate_dataset.load_settings", return_value=SimpleNamespace(processed=processed)))
        stack.enter_context(patch("training.generate_dataset.HybridRetriever", return_value=retriever))
        constructor = stack.enter_context(patch("training.generate_dataset.FreeAPIClient", return_value=client))
        network = stack.enter_context(patch("src.api_client.httpx.post", side_effect=AssertionError("Live API disabled in dataset tests")))
        yield SimpleNamespace(root=root, processed=processed, chunk=chunk, answer=answer,
                              retriever=retriever, client=client, constructor=constructor)
        network.assert_not_called()


def seed_supported_rows(fixture):
    questions = ("Routing", "Response", "Application", "Decorator", "Greeting",
                 "Method", "Handler", "Payload", "Import")
    rows = [make_record(question, fixture.answer, fixture.retriever.retrieve_top_k.return_value, True)
            for question in questions]
    save_splits(rows, fixture.processed / "generated")
    return rows


class DatasetTests(unittest.TestCase):
    def test_invalid_task_quote_is_retained_and_skipped_without_approval(self) -> None:
        with generation_fixture() as fixture:
            fixture.retriever.retrieve_candidates.return_value = [
                {**fixture.chunk, "chunk_id": "fixture" if index == 0 else str(index), "rrf_score": 0.01}
                for index in range(5)]
            proposal = {"question": "How can I implement a FastAPI greeting endpoint?", "answerable": True,
                        "task_type": "implementation", "behavior_quote": '@app.get("/invented")'}
            fixture.client.generate.side_effect = [
                json.dumps({"questions": [proposal]}),
                json.dumps({"questions": [{**proposal, "behavior_quote": '@app.get("/")'}]}),
            ]
            result = generate(target=1, max_batches=2, evidence_tasks=True)
            self.assertEqual(result["accepted"], 1)
            self.assertEqual(result["skipped"]["invalid_proposal_batch"], 1)
            destination = fixture.processed / "generated_evidence_tasks"
            rejected = list((destination / "rejected_proposals").glob("*.json"))
            self.assertEqual(len(rejected), 1)
            rejection = json.loads(rejected[0].read_text(encoding="utf-8"))
            self.assertEqual(rejection["status"], "rejected")
            self.assertIn("invented", rejection["response"])
            self.assertEqual(read_jsonl(destination / "fastapi_qa.jsonl")[0]["label_review"], "ai-review-required")
            progress = json.loads((destination / "generation_progress.json").read_text(encoding="utf-8"))
            self.assertEqual(progress["batch"], 2)
            fixture.client.generate.side_effect = ValueError("Invalid API response document")
            with self.assertRaisesRegex(ValueError, "Invalid API response document"):
                generate(target=2, max_batches=1, evidence_tasks=True)

    def test_task_quotes_reject_multiline_and_literal_newline_substitutions(self) -> None:
        with generation_fixture() as fixture:
            answer = select_evidence_answer(fixture.chunk)
            assert answer is not None
            proposal = {"question": "How do I declare the documented route?", "answerable": True,
                        "task_type": "implementation", "behavior_quote": '@app.get("/")\ndef root():'}
            for quote in (proposal["behavior_quote"], proposal["behavior_quote"].replace("\n", "\\n")):
                with self.subTest(quote=quote), self.assertRaisesRegex(ValueError, "intact span"):
                    parse_task_batch(json.dumps({"questions": [{**proposal, "behavior_quote": quote}]}), answer, set())
            messages = prepare_task_question_batch(fixture.chunk, answer, 0, 7600, set())
            assert messages is not None
            self.assertIn("single exact code line", messages[0]["content"])

    def test_source_experiment_is_isolated_and_still_excludes_active_legacy_data(self) -> None:
        with generation_fixture() as fixture:
            experiment = fixture.root / "experiment"
            staged = SimpleNamespace(root=experiment, processed=experiment / "processed")
            write_jsonl(staged.processed / "chunks.jsonl", [fixture.chunk])
            with patch("training.source_expansion.staged_settings", return_value=staged):
                plan = generation_plan(evidence_tasks=True, source_experiment=experiment)
                self.assertEqual(plan["eligible_evidence_answers"], 1)
                self.assertIn("experiment", plan["default_output_directory"])
                fixture.constructor.assert_not_called()
                seed_supported_rows(fixture)
                self.assertEqual(generation_plan(evidence_tasks=True, source_experiment=experiment)["eligible_evidence_answers"], 0)
                result = generate(target=1, max_batches=1, evidence_tasks=True, source_experiment=experiment)
                self.assertEqual(result["new_records"], 0)
                fixture.client.generate.assert_not_called()
                self.assertTrue((staged.processed / "generated_evidence_tasks/generation_report.json").exists())
                self.assertFalse((fixture.processed / "generated_evidence_tasks").exists())
            with self.assertRaisesRegex(ValueError, "evidence-task"):
                generate(source_experiment=experiment)

    def test_integration_task_prompt_does_not_imply_missing_fastapi_behavior(self) -> None:
        with generation_fixture() as fixture:
            chunk = {**fixture.chunk, "source_project": "pydantic"}
            answer = select_evidence_answer(chunk)
            assert answer is not None
            messages = prepare_task_question_batch(chunk, answer, 0, 7600, set())
            assert messages is not None
            self.assertIn("pydantic behavior relevant to FastAPI integration", messages[0]["content"])
            self.assertIn("Do not imply FastAPI endpoints", messages[0]["content"])
            self.assertIn(answer, messages[0]["content"])
            bound = request_token_bound(messages, TASK_MAX_TOKENS, TASK_BATCH_SCHEMA)
            self.assertIsNone(prepare_task_question_batch(chunk, answer, 0, bound - 1, set()))

    def test_task_generation_retrieves_each_question_and_resumes_by_task(self) -> None:
        with generation_fixture() as fixture:
            fixture.retriever.retrieve_candidates.return_value = [
                {**fixture.chunk, "chunk_id": "fixture" if index == 0 else str(index), "rrf_score": 0.01}
                for index in range(5)]
            first = {"question": "How can I implement a FastAPI greeting endpoint?", "answerable": True,
                     "task_type": "implementation", "behavior_quote": '@app.get("/")'}
            second = {"question": "What JSON payload does the greeting handler return?", "answerable": True,
                      "task_type": "response_behavior", "behavior_quote": 'return {"hello": "world"}'}
            fixture.client.generate.side_effect = [json.dumps({"questions": [first, second]})]
            report = generate(target=2, max_batches=1, evidence_tasks=True)
            self.assertEqual(report["new_records"], 2)
            fixture.client.generate.assert_called_once()
            self.assertEqual(fixture.client.generate.call_args.kwargs["response_schema"], TASK_BATCH_SCHEMA)
            self.assertEqual(fixture.client.generate.call_args.args[1], TASK_MAX_TOKENS)
            for proposal in (first, second):
                fixture.retriever.retrieve_candidates.assert_any_call(proposal["question"], 5)
            destination = fixture.processed / "generated_evidence_tasks"
            rows = read_jsonl(destination / "fastapi_qa.jsonl")
            self.assertEqual(len({row["evidence_code_id"] for row in rows}), 1)
            self.assertEqual(len({row["split_group"] for row in rows}), 1)
            self.assertTrue(all(row["label_review"] == "ai-review-required" and row["task_review"]["status"] == "pending" for row in rows))
            self.assertTrue(all(row["messages"][-1]["content"] == select_evidence_answer(fixture.chunk) for row in rows))
            write_jsonl(destination / "reviewed/fastapi_qa.jsonl", rows)
            third = {"question": "Which HTTP method is configured for the greeting route?", "answerable": True,
                     "task_type": "configuration", "behavior_quote": '@app.get("/")'}
            fixture.client.generate.side_effect = [json.dumps({"questions": [third]})]
            self.assertEqual(generate(target=3, max_batches=1, evidence_tasks=True)["new_records"], 1)
            later_rows = read_jsonl(destination / "fastapi_qa.jsonl")
            self.assertEqual(later_rows[:2], rows)
            rows = later_rows
            fixture.client.generate.side_effect = [json.dumps({"questions": [first]})]
            rejected_result = generate(target=4, max_batches=1, evidence_tasks=True)
            self.assertEqual(rejected_result["new_records"], 0)
            self.assertEqual(rejected_result["skipped"]["invalid_proposal_batch"], 1)
            self.assertEqual(read_jsonl(destination / "fastapi_qa.jsonl"), rows)
            with self.assertRaisesRegex(ValueError, "stale or legacy"):
                generate(destination=destination, evidence_variants=True)

    def test_task_generation_rejects_question_whose_source_is_not_retrieved(self) -> None:
        with generation_fixture() as fixture:
            proposals = [
                {"question": "How do I implement the greeting route?", "answerable": True,
                 "task_type": "implementation", "behavior_quote": '@app.get("/")'},
                {"question": "What JSON payload is returned?", "answerable": True,
                 "task_type": "response_behavior", "behavior_quote": 'return {"hello": "world"}'},
            ]

            def retrieve(question, count):
                return [{**fixture.chunk, "chunk_id": "fixture" if index == 0 and question != proposals[1]["question"] else str(index),
                         "rrf_score": 0.01} for index in range(count)]

            fixture.retriever.retrieve_candidates.side_effect = retrieve
            fixture.client.generate.side_effect = [json.dumps({"questions": proposals})]
            report = generate(target=2, max_batches=1, evidence_tasks=True)
            self.assertEqual(report["new_records"], 1)
            self.assertEqual(report["skipped"]["source_not_retrieved"], 1)

    def test_task_generation_keeps_negative_audit_and_balance(self) -> None:
        with generation_fixture() as fixture:
            fixture.retriever.retrieve_candidates.return_value = [
                {**fixture.chunk, "chunk_id": "fixture" if index == 0 else str(index), "rrf_score": 0.01}
                for index in range(5)]
            proposals = [{"question": question, "answerable": True, "task_type": task,
                          "behavior_quote": 'return {"hello": "world"}'}
                         for task, question in zip(
                             ("implementation", "input_contract", "response_behavior", "configuration", "error_behavior"),
                             ("Implementation sample?", "Input handling contract?", "Returned greeting payload?",
                              "Application configuration setting?", "Documented failure behavior?"))]
            fixture.client.generate.side_effect = [json.dumps({"questions": proposals[:2]}),
                                                   json.dumps({"questions": proposals[2:4]}),
                                                   json.dumps({"questions": proposals[4:]})]
            self.assertEqual(generate(target=6, max_batches=3, evidence_tasks=True)["new_records"], 5)
            fixture.client.generate.reset_mock()
            fixture.client.generate.side_effect = [json.dumps({"questions": [
                {"question": "Does FastAPI provide built-in lunar replication?", "answerable": False}]}), "UNSUPPORTED"]
            report = generate(target=6, max_batches=1, evidence_tasks=True)
            self.assertEqual(report["new_records"], 1)
            self.assertEqual(fixture.client.generate.call_count, 2)
            rows = read_jsonl(fixture.processed / "generated_evidence_tasks/fastapi_qa.jsonl")
            self.assertFalse(rows[-1]["answerable"])
            self.assertEqual(rows[-1]["messages"][-1]["content"], REFUSAL)
            self.assertEqual(rows[-1]["label_review"], "ai-review-required")
            self.assertIn("split_group", rows[-1])
            self.assertNotIn("task_type", rows[-1])

    def test_task_plan_and_generation_exclude_unclassified_legacy_code(self) -> None:
        with generation_fixture() as fixture:
            write_jsonl(fixture.processed / "chunks.jsonl", [fixture.chunk])
            plan = generation_plan(evidence_tasks=True)
            self.assertEqual(plan["remaining_task_slots_upper_bound"], 5)
            fixture.constructor.assert_not_called()
            seed_supported_rows(fixture)
            self.assertEqual(generation_plan(evidence_tasks=True)["remaining_task_slots_upper_bound"], 0)
            report = generate(target=2, max_batches=1, evidence_tasks=True)
            self.assertEqual(report["new_records"], 0)
            fixture.client.generate.assert_not_called()

    def test_task_families_join_shared_code_sources_and_exclude_heldout_components(self) -> None:
        with generation_fixture() as fixture:
            first = {**fixture.chunk, "included_sources": ["docs_src/example/tutorial001_an_py310.py"]}
            second = {**first, "chunk_id": "second", "source_url": "https://example.test/second/",
                      "section_url": "https://example.test/second/#example"}
            third = {**second, "chunk_id": "third", "source_url": "https://example.test/third/",
                     "section_url": "https://example.test/third/#example",
                     "included_sources": ["docs_src/example/tutorial001_py310.py"],
                     "content": 'Assign the documented integer value.\n\n```python\nvalue = 42\n```'}
            separate = {**third, "chunk_id": "separate", "source_url": "https://example.test/separate/",
                        "section_url": "https://example.test/separate/#example", "included_sources": [],
                        "content": 'Assign another documented integer value.\n\n```python\nvalue = 99\n```'}
            chunks = [first, second, third, separate]
            groups = code_family_groups(chunks)
            self.assertEqual(groups[first["source_url"]], groups[third["source_url"]])
            self.assertNotEqual(groups[first["source_url"]], groups[separate["source_url"]])
            self.assertEqual(groups, code_family_groups(list(reversed(chunks))))
            candidates, _ = task_generation_candidates(chunks, {second["section_url"]}, 0, 7600)
            self.assertEqual([chunk["chunk_id"] for chunk in candidates], ["separate"])

    def test_family_splits_keep_related_pages_together_as_rows_are_added(self) -> None:
        with generation_fixture() as fixture:
            rows = seed_supported_rows(fixture)
            for index, row in enumerate(rows):
                row.update(generation_source_url=f"https://example.test/page-{index}/", split_group="a" * 64)
            destination = fixture.processed / "families"
            save_splits(rows[:-1], destination, group_by_family=True)
            first_train = {row["id"] for row in read_jsonl(destination / "train.jsonl")}
            save_splits(rows, destination, group_by_family=True)
            train = read_jsonl(destination / "train.jsonl")
            validation = read_jsonl(destination / "validation.jsonl")
            self.assertTrue(not train or not validation)
            self.assertEqual(first_train, {row["id"] for row in train} - {rows[-1]["id"]})
            rows[0].pop("split_group")
            with self.assertRaisesRegex(ValueError, "pinned split group"):
                save_splits(rows, destination, group_by_family=True)

    def test_task_proposals_require_distinct_categories_questions_and_exact_behavior(self) -> None:
        with generation_fixture() as fixture:
            proposals = [
                {"question": "How can I implement a FastAPI greeting endpoint?", "answerable": True,
                 "task_type": "implementation", "behavior_quote": '@app.get("/")'},
                {"question": "What JSON payload does the greeting handler return?", "answerable": True,
                 "task_type": "response_behavior", "behavior_quote": 'return {"hello": "world"}'},
            ]
            text = json.dumps({"questions": proposals})
            self.assertEqual(parse_task_batch(text, fixture.answer, set()), proposals)
            for changes in ({"task_type": "implementation"}, {"task_type": "invented"},
                            {"question": proposals[0]["question"]}, {"behavior_quote": "invented_code()"}):
                invalid = [proposals[0], {**proposals[1], **changes}]
                with self.subTest(changes=changes), self.assertRaises(ValueError):
                    parse_task_batch(json.dumps({"questions": invalid}), fixture.answer, set())
            with self.assertRaisesRegex(ValueError, "repeated"):
                parse_task_batch(text, fixture.answer, {"implementation"})
            with self.assertRaisesRegex(ValueError, "one or two"):
                parse_task_batch(json.dumps({"questions": proposals + [{**proposals[0], "task_type": "configuration"}]}),
                                 fixture.answer, set())

    def test_task_prompt_bounds_schema_and_never_changes_answer(self) -> None:
        with generation_fixture() as fixture:
            answer = select_evidence_answers(fixture.chunk)[0]
            messages = prepare_task_question_batch(fixture.chunk, answer, 0, 7600, {"implementation"})
            self.assertIsNotNone(messages)
            assert messages is not None
            self.assertIn(answer, messages[0]["content"])
            bound = request_token_bound(messages, TASK_MAX_TOKENS, TASK_BATCH_SCHEMA)
            self.assertIsNotNone(prepare_task_question_batch(fixture.chunk, answer, 0, bound, {"implementation"}))
            self.assertIsNone(prepare_task_question_batch(fixture.chunk, answer, 0, bound - 1, {"implementation"}))
            with self.assertRaisesRegex(ValueError, "not an eligible"):
                prepare_task_question_batch(fixture.chunk, answer.replace('"world"', '"changed"'), 0, 7600, set())

    def test_variant_generation_resumes_without_repeating_code_or_mixing_modes(self) -> None:
        with generation_fixture() as fixture:
            fixture.chunk["content"] += '\n\nReturn a different documented value.\n\n```python\nvalue = 42\n```'
            fixture.retriever.retrieve_candidates.return_value = [
                {**fixture.chunk, "chunk_id": "fixture" if index == 0 else str(index), "rrf_score": 0.01}
                for index in range(5)]

            def propose(messages, *args, **kwargs):
                question = ("How do I assign the documented constant?" if "value = 42" in messages[0]["content"]
                            else "How can I return a greeting?")
                return json.dumps({"questions": [{"question": question, "answerable": True}]})

            fixture.client.generate.side_effect = propose
            report = generate(target=3, max_batches=4, evidence_variants=True)
            self.assertEqual(report["new_records"], 2)
            self.assertEqual(report["status"], "candidates_exhausted")
            self.assertEqual(fixture.client.generate.call_count, 2)
            destination = fixture.processed / "generated_evidence_variants"
            rows = read_jsonl(destination / "fastapi_qa.jsonl")
            self.assertEqual(len({row["evidence_code_id"] for row in rows}), 2)
            self.assertTrue(all(row["label_review"] == "ai-review-required" for row in rows))
            self.assertEqual({row["messages"][-1]["content"] for row in rows}, set(select_evidence_answers(fixture.chunk)))
            self.assertEqual(generate(target=3, max_batches=1, evidence_variants=True)["new_records"], 0)
            self.assertEqual(fixture.client.generate.call_count, 2)
            before = {path.name: path.read_bytes() for path in destination.iterdir()}
            with self.assertRaisesRegex(ValueError, "stale or legacy"):
                generate(destination=destination, evidence_first=True)
            self.assertEqual({path.name: path.read_bytes() for path in destination.iterdir()}, before)
            self.assertFalse((fixture.processed / "generated_evidence").exists())

    def test_variant_generation_excludes_code_in_previous_datasets(self) -> None:
        with generation_fixture() as fixture:
            seed_supported_rows(fixture)
            report = generate(target=1, max_batches=1, evidence_variants=True)
            self.assertEqual(report["new_records"], 0)
            fixture.client.generate.assert_not_called()

    def test_page_grouped_splits_are_disjoint_and_stable_when_rows_are_added(self) -> None:
        with generation_fixture() as fixture:
            rows = seed_supported_rows(fixture)
            for index, row in enumerate(rows):
                row["generation_source_url"] = f"https://example.test/page-{index // 2}/#section-{index}"
            destination = fixture.processed / "grouped"
            save_splits(rows, destination, group_by_source=True)
            train = read_jsonl(destination / "train.jsonl")
            validation = read_jsonl(destination / "validation.jsonl")
            train_pages = {row["generation_source_url"].split("#")[0] for row in train}
            validation_pages = {row["generation_source_url"].split("#")[0] for row in validation}
            self.assertTrue(train_pages.isdisjoint(validation_pages))
            original_validation_ids = {row["id"] for row in validation}
            extra = {**make_record("A distinct cookie question", fixture.answer, rows[0]["context_chunks"], True),
                     "generation_source_url": rows[0]["generation_source_url"]}
            save_splits(rows + [extra], destination, group_by_source=True)
            later_validation_ids = {row["id"] for row in read_jsonl(destination / "validation.jsonl")}
            self.assertEqual(later_validation_ids - {extra["id"]}, original_validation_ids)
            self.assertEqual(extra["id"] in later_validation_ids, rows[0]["id"] in original_validation_ids)
            invalid = [make_record("Missing source", fixture.answer, rows[0]["context_chunks"], True)]
            with self.assertRaisesRegex(ValueError, "generation source URL"):
                save_splits(invalid, fixture.processed / "invalid-grouped", group_by_source=True)
            self.assertFalse((fixture.processed / "invalid-grouped").exists())

    def test_variant_plan_deduplicates_code_and_excludes_reserved_sources(self) -> None:
        with generation_fixture() as fixture:
            second = 'Return a different documented value.\n\n```python\nvalue = 42\n```'
            chunk = {**fixture.chunk, "content": fixture.chunk["content"] + "\n\n" + second}
            duplicate = {**chunk, "chunk_id": "repeated", "section_url": "https://example.test/#other"}
            reserved = {**chunk, "chunk_id": "held-out", "source_url": "https://held-out.test/"}
            before = [dict(chunk), dict(duplicate), dict(reserved)]
            with patch("training.generate_dataset.reserved_section_urls", return_value={reserved["source_url"]}):
                write_jsonl(fixture.processed / "chunks.jsonl", before)
                report = generation_plan(evidence_variants=True)
            self.assertEqual(report["eligible_source_chunks"], 1)
            self.assertEqual(report["eligible_evidence_answers"], 2)
            self.assertTrue(report["code_deduplicated"])
            self.assertEqual(report["live_api_calls"], 0)
            self.assertFalse(report["retrieval_checked"])
            fixture.constructor.assert_not_called()
            self.assertFalse((fixture.processed / "generated_evidence_variants").exists())
            self.assertEqual(read_jsonl(fixture.processed / "chunks.jsonl"), before)

    def test_variant_prompt_selects_exact_answer_and_preserves_budget(self) -> None:
        with generation_fixture() as fixture:
            chunk = {**fixture.chunk, "content": fixture.chunk["content"] +
                     '\n\nReturn a different documented value.\n\n```python\nvalue = 42\n```'}
            answer = select_evidence_answers(chunk)[1]
            messages = prepare_evidence_question_batch(chunk, False, 0, 7600, fixed_answer=answer)
            self.assertIsNotNone(messages)
            self.assertIn(answer, messages[0]["content"])
            bound = request_token_bound(messages, 1024, QUESTION_BATCH_SCHEMA)
            self.assertIsNotNone(prepare_evidence_question_batch(chunk, False, 0, bound, fixed_answer=answer))
            self.assertIsNone(prepare_evidence_question_batch(chunk, False, 0, bound - 1, fixed_answer=answer))
            with self.assertRaisesRegex(ValueError, "not an eligible"):
                prepare_evidence_question_batch(chunk, False, 0, 7600, fixed_answer=answer.replace("42", "43"))

    def test_evidence_candidates_keep_distinct_whole_blocks(self) -> None:
        with generation_fixture() as fixture:
            extra = 'Return a different documented value.\n\n```python\nvalue = 42\n```'
            repeated = 'Different prose must not duplicate code.\n\n```python\nvalue=42\n```'
            fragment = 'This example references missing setup.\n\n```python\nmissing_app.run()\n```'
            chunk = {**fixture.chunk, "content": "\n\n".join([fixture.chunk["content"], extra, repeated, fragment])}
            before = dict(chunk)
            answers = select_evidence_answers(chunk)
            self.assertEqual(len(answers), 2)
            self.assertEqual(answers[0], select_evidence_answer(fixture.chunk))
            self.assertEqual(select_evidence_answer(chunk), answers[0])
            self.assertIn("value = 42", answers[1])
            for answer in answers:
                make_record("A supported implementation question", answer, [chunk] * 5, True)
            self.assertEqual(chunk, before)

    def test_evidence_generation_rejects_reserved_sources_without_requests(self) -> None:
        with generation_fixture() as fixture, patch("training.generate_dataset.reserved_section_urls") as reserved:
            reserved.return_value = {fixture.chunk["section_url"]}
            report = generate(target=1, max_batches=1, evidence_first=True)
            self.assertEqual(report["eligible_source_chunks"], 0)
            fixture.client.generate.assert_not_called()
            fixture.retriever.retrieve_candidates.assert_not_called()

    def test_evidence_generation_without_key_cannot_write_development_data(self) -> None:
        with generation_fixture() as fixture, patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "requires a configured free-tier API"):
                generate(evidence_first=True)
            fixture.constructor.assert_not_called()
            self.assertFalse((fixture.processed / "generated_evidence").exists())

    def test_evidence_generation_rejects_extra_questions_and_unsupported_labels(self) -> None:
        for proposals in ([{"question": "No suitable question", "answerable": False}],
                          [{"question": "One?", "answerable": True}, {"question": "Two?", "answerable": True}]):
            with self.subTest(proposals=proposals), generation_fixture() as fixture:
                fixture.retriever.retrieve_candidates.return_value = [
                    {**fixture.chunk, "chunk_id": "fixture" if index == 0 else str(index), "rrf_score": 0.01}
                    for index in range(5)]
                fixture.client.generate.side_effect = [json.dumps({"questions": proposals})]
                if len(proposals) > 1:
                    with self.assertRaisesRegex(RuntimeError, "Invalid structured proposal"):
                        generate(target=1, max_batches=1, evidence_first=True)
                else:
                    report = generate(target=1, max_batches=1, evidence_first=True)
                    self.assertEqual(report["skipped"]["wrong_label"], 1)
                fixture.client.generate.assert_called_once()
                self.assertFalse((fixture.processed / "generated_evidence/fastapi_qa.jsonl").exists())

    def test_evidence_generation_retains_negative_audit_and_balance(self) -> None:
        with generation_fixture() as fixture:
            fixture.retriever.retrieve_candidates.return_value = [
                {**fixture.chunk, "chunk_id": "fixture" if index == 0 else str(index), "rrf_score": 0.01}
                for index in range(5)]
            generate(target=1, max_batches=1, evidence_first=True)
            destination = fixture.processed / "generated_evidence"
            original = read_jsonl(destination / "fastapi_qa.jsonl")[0]
            metadata = {key: original[key] for key in ("retrieval_policy", "retrieval_fingerprint", "generation_policy",
                                                     "evidence_id", "evidence_chunk_id")}
            rows = [{**make_record(question, original["messages"][-1]["content"], original["context_chunks"], True), **metadata}
                    for question in ("Routing", "Response", "Application", "Decorator", "Greeting",
                                     "Method", "Handler", "Payload", "Import")]
            save_splits(rows, destination)
            fixture.client.generate.reset_mock()
            fixture.client.generate.side_effect = [json.dumps({"questions": [
                {"question": "Does FastAPI provide built-in lunar replication?", "answerable": False}]}), "UNSUPPORTED"]
            report = generate(target=10, max_batches=1, evidence_first=True)
            self.assertEqual(report["accepted"], 10)
            self.assertEqual(fixture.client.generate.call_count, 2)
            negative = read_jsonl(destination / "fastapi_qa.jsonl")[-1]
            self.assertEqual(negative["messages"][-1]["content"], REFUSAL)
            self.assertFalse(negative["answerable"])
            self.assertEqual(negative["label_review"], "ai-review-required")
            self.assertNotIn("evidence_id", negative)

    def test_evidence_plan_does_not_construct_client_or_retriever(self) -> None:
        with generation_fixture() as fixture:
            write_jsonl(fixture.processed / "chunks.jsonl", [fixture.chunk])
            plan = generation_plan(evidence_first=True)
            self.assertEqual(plan["eligible_source_chunks"], 1)
            self.assertEqual(plan["live_api_calls"], 0)
            self.assertFalse(plan["retrieval_checked"])
            fixture.constructor.assert_not_called()
            self.assertFalse((fixture.processed / "generated_evidence").exists())

    def test_evidence_generation_uses_one_request_and_cannot_mix_policies(self) -> None:
        with generation_fixture() as fixture:
            candidates = [{**fixture.chunk, "chunk_id": "fixture" if index == 0 else str(index),
                           "rrf_score": 1 / (60 + index)} for index in range(5)]
            fixture.retriever.retrieve_candidates.return_value = candidates
            report = generate(target=2, max_batches=2, evidence_first=True)
            self.assertEqual(report["new_records"], 1)
            self.assertEqual(report["status"], "candidates_exhausted")
            fixture.client.generate.assert_called_once()
            destination = fixture.processed / "generated_evidence"
            rows = read_jsonl(destination / "fastapi_qa.jsonl")
            self.assertEqual(rows[0]["messages"][-1]["content"], select_evidence_answer(fixture.chunk))
            self.assertEqual(rows[0]["context_chunks"], candidates)
            self.assertEqual(rows[0]["label_review"], "ai-review-required")
            self.assertEqual(rows[0]["evidence_chunk_id"], "fixture")
            review = write_review_sheet(destination).read_text(encoding="utf-8")
            self.assertIn("review delegated to AI", review)
            self.assertNotIn("Human decision: PENDING", review)
            self.assertIn("AI-assisted assessment: Not yet recorded.", review)
            self.assertFalse((fixture.processed / "generated_budget").exists())
            self.assertEqual(generate(target=2, max_batches=1, evidence_first=True)["new_records"], 0)
            fixture.client.generate.assert_called_once()
            before = {path.name: path.read_bytes() for path in destination.iterdir()}
            with self.assertRaisesRegex(ValueError, "stale or legacy"):
                generate(destination=destination, budget_selection=True)
            self.assertEqual({path.name: path.read_bytes() for path in destination.iterdir()}, before)
            (destination / "generation_progress.json").unlink()
            with self.assertRaisesRegex(ValueError, "Dataset retrieval policy differs"):
                generate(destination=destination, budget_selection=True)

    def test_evidence_generation_requires_exact_chunk_not_only_section(self) -> None:
        with generation_fixture() as fixture:
            candidates = [{**fixture.chunk, "chunk_id": "fixture" if index == 0 else str(index),
                           "rrf_score": 1 / (60 + index)} for index in range(5)]
            other_chunks = [{**chunk, "chunk_id": "other" + chunk["chunk_id"]} for chunk in candidates]
            fixture.retriever.retrieve_candidates.side_effect = [candidates, other_chunks]
            report = generate(target=1, max_batches=1, evidence_first=True)
            self.assertEqual(report["skipped"]["source_not_retrieved"], 1)
            self.assertEqual(report["accepted"], 0)
            fixture.client.generate.assert_called_once()

    def test_evidence_selection_preserves_whole_code_and_adjacent_prose(self) -> None:
        with generation_fixture() as fixture:
            chunk = {**fixture.chunk, "content": "Unrelated earlier discussion.\n\n" + fixture.chunk["content"]}
            original = dict(chunk)
            answer = select_evidence_answer(chunk)
            self.assertIsNotNone(answer)
            self.assertIn("Return a greeting using this route.", answer)
            self.assertNotIn("Unrelated earlier discussion", answer)
            self.assertEqual(answer_quality_issues(answer), [])
            make_record("How can I return a greeting?", answer, [chunk] * 5, True)
            self.assertEqual(chunk, original)
            messages = prepare_evidence_question_batch(chunk, False, 0, 7600)
            self.assertIn(answer, messages[0]["content"])
            self.assertNotIn("Unrelated earlier discussion", messages[0]["content"])
            bound = request_token_bound(messages, 1024, QUESTION_BATCH_SCHEMA)
            self.assertIsNotNone(prepare_evidence_question_batch(chunk, False, 0, bound))
            self.assertIsNone(prepare_evidence_question_batch(chunk, False, 0, bound - 1))

    def test_evidence_selection_rejects_fragments_and_missing_local_prose(self) -> None:
        with generation_fixture() as fixture:
            for content in ("```python\nvalue = 1\n```",
                            "Earlier prose is not a heading.\n\n## Different topic\n\n```python\nvalue = 1\n```",
                            "A documented Python implementation.\n\n```python\napp.run()\n```",
                            "The same applies to this route.\n\n```python\nvalue = 1\n```",
                            "A documented Python implementation.\n\n```bash\necho hello\n```\n\n```python\nvalue = 1\n```"):
                with self.subTest(content=content):
                    chunk = {**fixture.chunk, "content": content}
                    self.assertIsNone(select_evidence_answer(chunk))
                    self.assertIsNone(prepare_evidence_question_batch(chunk, False, 0, 7600))
            self.assertEqual(prepare_evidence_question_batch(fixture.chunk, True, 1, 7600),
                             prepare_question_batch(fixture.chunk, True, 1, 7600))

    def test_budget_generation_without_key_does_not_write_development_rows(self) -> None:
        with generation_fixture() as fixture, patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "requires a configured free-tier API"):
                generate(budget_selection=True)
            fixture.constructor.assert_not_called()
            self.assertFalse((fixture.processed / "generated_budget").exists())

    def test_budget_generation_rejects_legacy_rows_even_without_progress(self) -> None:
        with generation_fixture() as fixture:
            seed_supported_rows(fixture)
            destination = fixture.processed / "generated"
            before = {path.name: path.read_bytes() for path in destination.iterdir()}
            with self.assertRaisesRegex(ValueError, "Dataset retrieval policy differs"):
                generate(destination=destination, budget_selection=True)
            self.assertEqual({path.name: path.read_bytes() for path in destination.iterdir()}, before)
            fixture.client.generate.assert_not_called()
            fixture.client.close.assert_called_once()

    def test_review_sheet_preserves_answer_evidence_and_existing_decisions(self) -> None:
        with generation_fixture() as fixture:
            rows = seed_supported_rows(fixture)
            destination = fixture.processed / "generated"
            before = {path.name: path.read_bytes() for path in destination.iterdir()}
            review = write_review_sheet(destination)
            content = review.read_text(encoding="utf-8")
            self.assertEqual(content.count("Human decision: PENDING"), len(rows))
            for row in rows:
                self.assertIn(row["question"], content)
                self.assertIn(row["messages"][-1]["content"], content)
                self.assertIn(row["context_chunks"][0]["content"], content)
            with self.assertRaises(FileExistsError):
                write_review_sheet(destination)
            self.assertEqual(review.read_text(encoding="utf-8"), content)
            self.assertEqual({name: (destination / name).read_bytes() for name in before}, before)
            fixture.constructor.assert_not_called()

    def test_review_sheet_requires_existing_data(self) -> None:
        with generation_fixture() as fixture:
            with self.assertRaisesRegex(ValueError, "No dataset"):
                write_review_sheet(fixture.processed / "missing")
            self.assertFalse((fixture.processed / "missing").exists())

    def test_budget_generation_uses_whole_candidates_and_records_policy(self) -> None:
        with generation_fixture() as fixture:
            candidates = [{**fixture.chunk, "chunk_id": str(index), "rrf_score": 1 / (60 + index)} for index in range(6)]
            candidates[0]["content"] += "x" * 8000
            fixture.retriever.retrieve_candidates.return_value = candidates
            report = generate(target=1, max_batches=1, budget_selection=True)
            rows = read_jsonl(fixture.processed / "generated_budget/fastapi_qa.jsonl")
            self.assertEqual(report["new_records"], 1)
            self.assertEqual(rows[0]["context_chunks"], candidates[1:])
            self.assertEqual(rows[0]["retrieval_policy"], report["retrieval_policy"])
            self.assertEqual(rows[0]["retrieval_fingerprint"], report["retrieval_fingerprint"])
            fixture.retriever.retrieve_top_k.assert_not_called()
            self.assertEqual(fixture.retriever.retrieve_candidates.call_count, 2)
            for call in fixture.client.generate.call_args_list:
                self.assertLessEqual(request_token_bound(*call.args, **call.kwargs), 7600)
            fixture.client.generate.reset_mock()
            self.assertEqual(generate(target=1, max_batches=1, budget_selection=True)["new_records"], 0)
            fixture.client.generate.assert_not_called()
            fixture.client.maximum_request_tokens = 7500
            with self.assertRaisesRegex(ValueError, "stale or legacy"):
                generate(target=1, max_batches=1, budget_selection=True)
            fixture.client.generate.assert_not_called()
            with self.assertRaisesRegex(ValueError, "stale or legacy"):
                generate(target=1, max_batches=1, destination=fixture.processed / "generated_budget")

    def test_budget_generation_rejects_legacy_progress_without_writes(self) -> None:
        with generation_fixture() as fixture:
            progress = fixture.processed / "generated_budget/generation_progress.json"
            write_json(progress, {"batch": 4, "corpus_fingerprint": "fixture-corpus"})
            before = progress.read_bytes()
            with self.assertRaisesRegex(ValueError, "stale or legacy"):
                generate(target=1, max_batches=1, budget_selection=True)
            self.assertEqual(progress.read_bytes(), before)
            fixture.client.generate.assert_not_called()
            fixture.client.close.assert_called_once()

    def test_budget_generation_skips_infeasible_context_without_api(self) -> None:
        with generation_fixture() as fixture:
            fixture.retriever.retrieve_candidates.return_value = [
                {**fixture.chunk, "chunk_id": str(index), "rrf_score": 0.01, "content": "x" * 8000} for index in range(5)]
            report = generate(target=1, max_batches=1, budget_selection=True)
            self.assertEqual(report["new_records"], 0)
            fixture.client.generate.assert_not_called()
            fixture.retriever.retrieve_top_k.assert_not_called()

    def test_generation_excludes_questions_from_other_trial_folders(self) -> None:
        with generation_fixture() as fixture:
            previous = fixture.processed / "budget_answer_trial/fastapi_qa.jsonl"
            write_jsonl(previous, [{"question": "How can I return a greeting?"}])
            before = previous.read_bytes()
            report = generate(target=1, max_batches=1)
            self.assertEqual(report["skipped"]["duplicate_or_reserved_question"], 1)
            self.assertEqual(previous.read_bytes(), before)
            fixture.client.generate.assert_called_once()

    def test_positive_answer_instructions_require_exact_spans_and_whole_python(self) -> None:
        with generation_fixture() as fixture:
            proposal = prepare_question_batch(fixture.chunk, False, 0, 7600)
            assert proposal is not None
            self.assertIn("one to five distinct objects", proposal[0]["content"])
            self.assertIn("Never ask to modify or extend the example", proposal[0]["content"])
            self.assertIn("changed return values", proposal[0]["content"])
            self.assertIn("Prefer one well-supported question over five variations", proposal[0]["content"])
            self.assertIn("one contiguous prose span verbatim", proposal[0]["content"])
            self.assertIn("Exclude shell-command-only and import-list-only tasks", proposal[0]["content"])
            chunks = fixture.retriever.retrieve_top_k.return_value
            positive = prepare_answer_request("How do I return a greeting?", chunks, True, 7600)
            assert positive is not None
            messages, output = positive
            self.assertIn("ONE contiguous prose span", messages[0]["content"])
            self.assertIn("Markdown and punctuation", messages[0]["content"])
            self.assertIn("ONE ENTIRE supplied Python block", messages[0]["content"])
            self.assertIn("priority over brevity", messages[0]["content"])
            bound = request_token_bound(messages, output)
            self.assertIsNone(prepare_answer_request("How do I return a greeting?", chunks, True, bound - 1))
            self.assertIsNotNone(prepare_answer_request("How do I return a greeting?", chunks, True, bound))
            negative = prepare_answer_request("Unsupported feature?", chunks, False, 7600)
            assert negative is not None
            self.assertNotIn("For dataset answers", negative[0][0]["content"])
            self.assertEqual(negative[1], 512)

    def test_structured_batch_requires_exact_wrapper_and_valid_items(self) -> None:
        question = {"question": 'How do I use "json_schema_extra"?', "answerable": True}
        self.assertEqual(parse_batch(json.dumps({"questions": [question]}), structured=True), [question])
        for invalid in ([question], {"questions": [question], "extra": True}, {"questions": []},
                        {"questions": [{**question, "answerable": "true"}]}, {"questions": [question] * 6},
                        {"questions": [{**question, "question": "x" * 501}]}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                parse_batch(json.dumps(invalid), structured=True)
        with self.assertRaises(ValueError):
            parse_batch('{"questions": [{"question": "Q?", \\"answerable\\": true}]}', structured=True)

    def test_invalid_structured_batch_stops_without_another_request(self) -> None:
        with generation_fixture() as fixture:
            fixture.client.generate.side_effect = ['{"questions": []}', AssertionError("Must stop")]
            with self.assertRaisesRegex(RuntimeError, "Invalid structured proposal"):
                generate(target=5, max_batches=10)
            fixture.client.generate.assert_called_once()
            fixture.retriever.retrieve_top_k.assert_called_once_with("Fixture: Greeting", 5)
            report = json.loads((fixture.processed / "generated/generation_report.json").read_text())
            self.assertEqual(report["status"], "stopped_on_error")

    def test_json_batch(self) -> None:
        self.assertEqual(len(parse_batch('```json\n[{"question":"Q?","answerable":false}]\n```')), 1)
        with self.assertRaises(ValueError):
            parse_batch('{"question":"Q?"}')

    def test_batch_rejects_empty_oversized_and_unexpected_fields(self) -> None:
        for batch in ([], [{"question": " ", "answerable": True}],
                      [{"question": "Q" * 501, "answerable": True}],
                      [{"question": "Q?", "answerable": True, "extra": "ignored?"}],
                      [{"question": "Q?", "answerable": 1}],
                      [{"question": "Q?", "answerable": True}] * 6):
            with self.subTest(batch=batch), self.assertRaises(ValueError):
                parse_batch(json.dumps(batch))

    def test_static_code_screen_rejects_fragments_without_executing(self) -> None:
        self.assertIn("missing_globals:SQLModel,engine", python_example_issues(
            "def create_db_and_tables():\n    SQLModel.metadata.create_all(engine)"))
        self.assertIn("missing_globals:app,items", python_example_issues(
            '@app.get("/items")\nasync def stream():\n    for item in items:\n        yield item'))
        self.assertIn("illustration_only", python_example_issues("from main import app"))
        self.assertIn("relative_or_wildcard_import", python_example_issues("from .main import app"))
        self.assertEqual(python_example_issues("def broken(:"), ["invalid_python"])
        self.assertEqual(python_example_issues(
            'from fastapi import FastAPI\napp = FastAPI()\n@app.get("/")\ndef root():\n    return {"hello": "world"}'), [])
        self.assertEqual(python_example_issues(
            "def outer(value):\n    def inner():\n        return value\n    return [inner() for index in range(2)]"), [])

    def test_answer_screen_flags_context_dependent_prose_and_links(self) -> None:
        answer = ('**Answer**\n\nThe same applies to [encoding](./encoder.md).\n\n'
                  '**Code Example**\n\n```python\nvalue = 1\n```\n\n**Source**\n\nFixture https://example.test/')
        self.assertEqual(answer_quality_issues(answer), ["context_dependent_prose", "relative_documentation_link"])

    def test_candidates_exclude_reserved_fragments_and_oversized_sections(self) -> None:
        good = {"chunk_id": "good", "source_url": "https://example.test/", "section_url": "https://example.test/#good",
                "content": "A complete fixture.\n```python\nvalue = 1\n```"}
        reserved = {**good, "chunk_id": "reserved", "section_url": "https://example.test/#reserved"}
        fragment = {**good, "chunk_id": "fragment", "content": "```python\nfrom main import app\n```"}
        oversized = {**good, "chunk_id": "oversized", "content": good["content"] + "x" * 8000}
        self.assertEqual(generation_candidates([reserved, fragment, oversized, good], {reserved["section_url"]}, False, 0, 7600), [good])

    def test_generation_accepts_into_separate_output_with_pending_review(self) -> None:
        with generation_fixture() as fixture:
            main = fixture.processed / "fastapi_qa.jsonl"
            pilot = fixture.processed / "pilot/fastapi_qa.jsonl"
            write_jsonl(main, [{"question": "Explain dependency scopes and cleanup."}])
            write_jsonl(pilot, [{"question": "Can a response set authentication cookies?"}])
            before = (main.read_bytes(), pilot.read_bytes())
            report = generate(target=1, max_batches=1)
            rows = read_jsonl(fixture.processed / "generated/fastapi_qa.jsonl")
            self.assertEqual(report["status"], "target_reached")
            self.assertEqual(report["new_records"], 1)
            self.assertEqual(rows[0]["context_chunks"], fixture.retriever.retrieve_top_k.return_value)
            self.assertEqual(rows[0]["label_review"], "human-review-required")
            self.assertEqual(rows[0]["quality_screen"], "static-only-not-executed")
            self.assertEqual((main.read_bytes(), pilot.read_bytes()), before)
            self.assertEqual(fixture.client.generate.call_args_list[0].kwargs["response_schema"], QUESTION_BATCH_SCHEMA)
            self.assertEqual(fixture.client.generate.call_args_list[1].kwargs, {})
            for call in fixture.client.generate.call_args_list:
                self.assertLessEqual(request_token_bound(*call.args, **call.kwargs), 7600)
            fixture.client.close.assert_called_once()
            fixture.client.generate.reset_mock()
            self.assertEqual(generate(target=1, max_batches=1)["new_records"], 0)
            fixture.client.generate.assert_not_called()

    def test_generation_stops_after_rejected_labels_and_resumes_page_counts(self) -> None:
        with generation_fixture() as fixture:
            second = {**fixture.chunk, "chunk_id": "other", "source_url": "https://other.test/",
                      "section_url": "https://other.test/#greeting", "content": fixture.chunk["content"] + "\nSECOND_PAGE_MARKER"}
            fixture.retriever.chunks.append(second)
            fixture.retriever.retrieve_top_k.return_value[-1] = dict(second)
            fixture.client.generate.side_effect = None
            fixture.client.generate.return_value = json.dumps({"questions": [{"question": "Unsupported fixture?", "answerable": False}]})
            report = generate(target=2, max_batches=2)
            self.assertEqual(report["status"], "batch_limit_reached")
            self.assertEqual(report["skipped"]["wrong_label"], 2)
            self.assertEqual(fixture.client.generate.call_count, 2)
            progress_path = fixture.processed / "generated/generation_progress.json"
            progress = json.loads(progress_path.read_text())
            self.assertEqual(sorted(progress["page_attempts"].values()), [1, 1])
            generate(target=2, max_batches=1)
            self.assertEqual(json.loads(progress_path.read_text())["batch"], 3)

    def test_generation_skips_oversized_context_before_answer_call(self) -> None:
        with generation_fixture() as fixture:
            probe_chunks = [dict(chunk) for chunk in fixture.retriever.retrieve_top_k.return_value]
            fixture.retriever.retrieve_top_k.return_value[0]["content"] = "x" * 8000
            fixture.retriever.retrieve_top_k.side_effect = [probe_chunks, fixture.retriever.retrieve_top_k.return_value]
            report = generate(target=1, max_batches=1)
            self.assertEqual(report["skipped"]["context_does_not_fit"], 1)
            self.assertEqual(fixture.client.generate.call_count, 1)
            self.assertFalse((fixture.processed / "generated/fastapi_qa.jsonl").exists())

    def test_generation_requires_proposal_source_in_retrieval(self) -> None:
        with generation_fixture() as fixture:
            probe_chunks = [dict(chunk) for chunk in fixture.retriever.retrieve_top_k.return_value]
            for chunk in fixture.retriever.retrieve_top_k.return_value:
                chunk["section_url"] = "https://other.test/#missing"
            fixture.retriever.retrieve_top_k.side_effect = [probe_chunks, fixture.retriever.retrieve_top_k.return_value]
            report = generate(target=1, max_batches=1)
            self.assertEqual(report["skipped"]["source_not_retrieved"], 1)
            self.assertEqual(fixture.client.generate.call_count, 1)

    def test_source_probe_rejects_oversized_context_without_api_and_advances_progress(self) -> None:
        with generation_fixture() as fixture:
            fixture.retriever.retrieve_top_k.return_value[0]["content"] = "x" * 8000
            report = generate(target=1, max_batches=1)
            fixture.client.generate.assert_not_called()
            self.assertEqual(report["skipped"]["source_probe_context_does_not_fit"], 1)
            progress = json.loads((fixture.processed / "generated/generation_progress.json").read_text())
            self.assertEqual(progress["batch"], 1)
            self.assertEqual(progress["page_attempts"], {fixture.chunk["source_url"]: 1})
            generate(target=1, max_batches=1)
            fixture.client.generate.assert_not_called()
            self.assertEqual(json.loads((fixture.processed / "generated/generation_progress.json").read_text())["batch"], 2)

    def test_source_probe_requires_source_match_without_api(self) -> None:
        with generation_fixture() as fixture:
            for chunk in fixture.retriever.retrieve_top_k.return_value:
                chunk["section_url"] = "https://other.test/#missing"
            report = generate(target=1, max_batches=1)
            fixture.client.generate.assert_not_called()
            self.assertEqual(report["skipped"]["source_probe_not_retrieved"], 1)

    def test_generation_rejects_source_matched_fragment(self) -> None:
        with generation_fixture() as fixture:
            fragment = "def incomplete():\n    return missing_dependency()"
            for chunk in fixture.retriever.retrieve_top_k.return_value:
                chunk["content"] += f"\n```python\n{fragment}\n```"
            answer = ('**Answer**\n\nReturn a greeting using this route.\n\n**Code Example**\n\n'
                      f'```python\n{fragment}\n```\n\n**Source**\n\nFixture Greeting https://example.test/#greeting')
            fixture.client.generate.side_effect = [json.dumps({"questions": [{"question": "How can I return a greeting?", "answerable": True}]}), answer]
            report = generate(target=1, max_batches=1)
            self.assertEqual(report["new_records"], 0)
            self.assertEqual(report["skipped"]["missing_globals:missing_dependency"], 1)

    def test_negative_audit_is_marked_provisional_and_obeys_target(self) -> None:
        with generation_fixture() as fixture:
            seed_supported_rows(fixture)
            write_json(fixture.processed / "generated/generation_progress.json",
                       {"batch": 4, "corpus_fingerprint": "fixture-corpus"})
            questions = [{"question": "Can FastAPI replicate a lunar database?", "answerable": False},
                         {"question": "Does FastAPI automate satellite telemetry?", "answerable": False}]
            fixture.client.generate.side_effect = [json.dumps({"questions": questions}), "UNSUPPORTED"]
            report = generate(target=100, max_batches=1)
            row = next(row for row in read_jsonl(fixture.processed / "generated/fastapi_qa.jsonl") if not row["answerable"])
            self.assertFalse(row["answerable"])
            self.assertEqual(row["messages"][-1]["content"], REFUSAL)
            self.assertEqual(row["quality_screen"], "retrieval-only-negative-audit-not-corpus-proof")
            self.assertEqual(report["skipped"]["negative_balance_reached"], 1)
            self.assertEqual(fixture.client.generate.call_count, 2)
            self.assertEqual(fixture.client.generate.call_args.args[1], 512)

    def test_trial_starts_with_positive_examples_instead_of_waiting_for_negatives(self) -> None:
        with generation_fixture() as fixture:
            report = generate(target=10, max_batches=1)
            rows = read_jsonl(fixture.processed / "generated/fastapi_qa.jsonl")
            self.assertEqual(report["accepted"], 1)
            self.assertTrue(rows[0]["answerable"])

    def test_empty_negative_audit_stops_before_spending_more_requests(self) -> None:
        with generation_fixture() as fixture:
            seed_supported_rows(fixture)
            original = (fixture.processed / "generated/fastapi_qa.jsonl").read_bytes()
            write_json(fixture.processed / "generated/generation_progress.json",
                       {"batch": 4, "corpus_fingerprint": "fixture-corpus"})
            questions = [{"question": "Does FastAPI support lunar replication?", "answerable": False},
                         {"question": "Can FastAPI configure satellite routing?", "answerable": False}]
            fixture.client.generate.side_effect = [json.dumps({"questions": questions}), "", AssertionError("Must stop after empty audit")]
            with self.assertRaisesRegex(RuntimeError, "Empty negative-audit"):
                generate(target=10, max_batches=2)
            self.assertEqual(fixture.client.generate.call_count, 2)
            self.assertEqual((fixture.processed / "generated/fastapi_qa.jsonl").read_bytes(), original)
            report = json.loads((fixture.processed / "generated/generation_report.json").read_text())
            self.assertEqual(report["status"], "stopped_on_error")

    def test_fifth_batch_waits_for_accepted_positive_examples(self) -> None:
        with generation_fixture() as fixture:
            write_json(fixture.processed / "generated/generation_progress.json",
                       {"batch": 4, "corpus_fingerprint": "fixture-corpus"})
            generate(target=1000, max_batches=1)
            self.assertIn("label true", fixture.client.generate.call_args_list[0].args[0][0]["content"])
            self.assertTrue(read_jsonl(fixture.processed / "generated/fastapi_qa.jsonl")[0]["answerable"])

    def test_existing_refusal_imbalance_requires_positive_generation(self) -> None:
        with generation_fixture() as fixture:
            positives = seed_supported_rows(fixture)[:3]
            negatives = [make_record(question, REFUSAL, fixture.retriever.retrieve_top_k.return_value, False)
                         for question in ("Lunar", "Satellite", "Martian", "Orbital", "Stellar", "Comet", "Asteroid")]
            save_splits(positives + negatives, fixture.processed / "generated")
            write_json(fixture.processed / "generated/generation_progress.json",
                       {"batch": 4, "corpus_fingerprint": "fixture-corpus"})
            generate(target=1000, max_batches=1)
            self.assertIn("label true", fixture.client.generate.call_args_list[0].args[0][0]["content"])
            rows = read_jsonl(fixture.processed / "generated/fastapi_qa.jsonl")
            self.assertEqual(sum(not row["answerable"] for row in rows), 7)
            self.assertTrue(all(row in rows for row in positives + negatives))

    def test_negative_quota_can_finish_target_after_positive_quota(self) -> None:
        with generation_fixture() as fixture:
            seed_supported_rows(fixture)
            fixture.client.generate.side_effect = [json.dumps({"questions": [{"question": "Lunar replication?", "answerable": False}]}), "UNSUPPORTED"]
            self.assertEqual(generate(target=10, max_batches=1)["status"], "target_reached")

    def test_rejected_answers_report_exact_validation_reason(self) -> None:
        for answer, reason in ((REFUSAL, "label_mismatch"), ("Malformed", "invalid_format")):
            with self.subTest(reason=reason), generation_fixture() as fixture:
                fixture.client.generate.side_effect = [json.dumps({"questions": [{"question": "Return a greeting?", "answerable": True}]}), answer]
                report = generate(target=1, max_batches=1)
                self.assertEqual(report["skipped"]["invalid_answer"], 1)
                self.assertEqual(report["skipped"][f"invalid_answer:{reason}"], 1)

    def test_generation_stops_on_budget_error_and_retains_accepted_rows(self) -> None:
        with generation_fixture() as fixture:
            questions = [{"question": "How can I return a greeting?", "answerable": True},
                         {"question": "Can I register a GET handler at the root URL?", "answerable": True}]
            fixture.client.generate.side_effect = [json.dumps({"questions": questions}), fixture.answer, RuntimeError("Budget exhausted")]
            with self.assertRaisesRegex(RuntimeError, "Budget exhausted"):
                generate(target=2, max_batches=1)
            self.assertEqual(len(read_jsonl(fixture.processed / "generated/fastapi_qa.jsonl")), 1)
            report = json.loads((fixture.processed / "generated/generation_report.json").read_text())
            self.assertEqual(report["status"], "stopped_on_error")
            self.assertEqual(report["accepted"], 1)
            fixture.client.close.assert_called_once()

    def test_generation_with_no_eligible_sources_never_calls_api(self) -> None:
        with generation_fixture() as fixture:
            fixture.chunk["content"] = "x" * 8000
            self.assertEqual(generate(target=1, max_batches=1)["status"], "candidates_exhausted")
            fixture.client.generate.assert_not_called()

    def test_plan_only_reads_sources_without_client_or_outputs(self) -> None:
        with generation_fixture() as fixture:
            write_jsonl(fixture.processed / "chunks.jsonl", [fixture.chunk])
            report = generation_plan()
            self.assertEqual(report["eligible_source_chunks"], 1)
            self.assertEqual(report["live_api_calls"], 0)
            self.assertFalse(report["retrieval_checked"])
            fixture.constructor.assert_not_called()
            fixture.retriever.retrieve_top_k.assert_not_called()
            self.assertFalse((fixture.processed / "generated").exists())

    def test_generation_rejects_invalid_run_limits(self) -> None:
        with generation_fixture() as fixture:
            for target, batches in ((0, 1), (1, 0), (-1, 1)):
                with self.assertRaises(ValueError):
                    generate(target=target, max_batches=batches)
            fixture.constructor.assert_not_called()

    def test_near_duplicate(self) -> None:
        self.assertTrue(near_duplicate("How do I use Depends?", "How do I use Depends!"))
        self.assertFalse(near_duplicate("How do I upload files?", "Explain middleware execution."))

    def test_pilot_splits_use_explicit_directory(self) -> None:
        chunk = {"page_title": "Fixture", "section": "Example", "section_url": "https://example.test/#example", "content": "Fixture"}
        row = make_record("Unsupported fixture question?", REFUSAL, [chunk] * 5, False)
        with tempfile.TemporaryDirectory() as temporary, patch("training.generate_dataset.reserved_questions", return_value=[]), patch("training.generate_dataset.ROOT", Path(temporary) / "untouched"):
            destination = Path(temporary) / "pilot"
            save_splits([row], destination)
            self.assertTrue((destination / "fastapi_qa.jsonl").is_file())
            self.assertFalse((Path(temporary) / "untouched").exists())

    def test_refusal_label_consistency_with_spacing(self) -> None:
        chunk = {"page_title": "Fixture", "section": "Example", "section_url": "https://example.test/#example", "content": "Fixture"}
        answer = REFUSAL.replace("\n\n", "  \n")
        row = make_record("Unsupported fixture?", answer, [chunk] * 5, False)
        self.assertEqual(row["messages"][-1]["content"], REFUSAL)
        with self.assertRaises(ValueError):
            make_record("Supported fixture?", answer, [chunk] * 5, True)

    def test_pilot_bound_reserves_output_and_framing(self) -> None:
        messages = [{"role": "user", "content": "test"}]
        self.assertEqual(pilot_token_bound(messages, 1024), 256 + 64 + 4 + 1024)
        self.assertGreater(pilot_token_bound(messages, 1024), pilot_token_bound(messages, 512))

    def test_source_preparation_keeps_whole_content_and_reserves_output(self) -> None:
        chunk = {"content": "Whole documentation section"}
        prepared = prepare_question_batch(chunk, False, 0, 7600)
        assert prepared is not None
        self.assertIn(chunk["content"], prepared[0]["content"])
        bound = request_token_bound(prepared, 1024, QUESTION_BATCH_SCHEMA)
        self.assertEqual(prepare_question_batch(chunk, False, 0, bound), prepared)
        self.assertIsNone(prepare_question_batch(chunk, False, 0, bound - 1))
        self.assertIsNone(prepare_question_batch({"content": "x" * 8000}, True, 0, 7600))

    def test_retrieved_preparation_preserves_five_chunks(self) -> None:
        chunks = [{"page_title": "Fixture", "section": "Example", "section_url": f"https://example.test/#{index}",
                   "content": f"Whole section {index}"} for index in range(5)]
        original = [dict(chunk) for chunk in chunks]
        for answerable in (True, False):
            prepared = prepare_answer_request("Question?", chunks, answerable, 7600)
            self.assertIsNotNone(prepared)
            messages, output = prepared
            for chunk in chunks:
                self.assertIn(chunk["content"], messages[-1]["content"])
            bound = pilot_token_bound(messages, output)
            self.assertIsNone(prepare_answer_request("Question?", chunks, answerable, bound - 1))
            self.assertEqual(prepare_answer_request("Question?", chunks, answerable, bound), prepared)
        self.assertEqual(chunks, original)
        self.assertIsNone(prepare_answer_request("Question?", chunks[:4], True, 7600))
        chunks[0]["content"] = "x" * 8000
        self.assertIsNone(prepare_answer_request("Question?", chunks, False, 7600))