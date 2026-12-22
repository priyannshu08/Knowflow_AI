import tempfile
import unittest
import json
import io
import os
import zipfile
from pathlib import Path
from unittest.mock import MagicMock, patch

from src.ingest import audit_source_coverage, main, normalize_markdown, resolve_includes
from src.chunking import chunk_document, chunk_evidence_document, sections
from src.config import Settings


class IngestionTests(unittest.TestCase):
    def test_staged_settings_reject_changed_corpus_and_runtime(self) -> None:
        from training.source_expansion import staged_settings
        from src.utils import sha256_file, write_json

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            destination = root / "experiment"
            active = root / "data/processed/chunks.jsonl"
            staged = destination / "processed/chunks.jsonl"
            for path in (active, staged):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("[]", encoding="utf-8")
            (destination / "data/chroma_db").mkdir(parents=True)
            write_json(destination / "report.json", {"status": "staged_not_promoted",
                       "active_corpus_sha256": sha256_file(active),
                       "sources": {name: {"version": "fixture"} for name in ("pydantic", "starlette")}})
            write_json(destination / "retrieval_preflight.json", {"status": "heading_preflight_only",
                       "chunks_sha256": sha256_file(staged)})
            with patch("training.source_expansion.ROOT", root), patch("training.source_expansion.version", return_value="fixture"):
                self.assertEqual(staged_settings(destination).root, destination.resolve())
                with patch("training.source_expansion.version", return_value="changed"):
                    with self.assertRaisesRegex(ValueError, "Runtime versions"):
                        staged_settings(destination)
                staged.write_text("changed", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "changed after retrieval"):
                    staged_settings(destination)

    def test_integration_retrieval_preflight_uses_isolated_index_and_real_source_checks(self) -> None:
        from training.source_expansion import IntegrationSettings, retrieval_preflight
        from src.utils import write_json, write_jsonl

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            destination = root / "experiment"
            (root / "data/chroma_db").mkdir(parents=True)
            (root / "data/chroma_db/fixture").write_text("active index", encoding="utf-8")
            write_json(destination / "report.json", {"status": "staged_not_promoted"})
            chunks = [{"chunk_id": str(index), "page_title": "Input", "section": "Validation",
                       "section_url": "https://example.test/#validation", "source_url": "https://example.test/",
                       "content": "A short validation explanation.", "rrf_score": 0.01} for index in range(5)]
            write_jsonl(destination / "processed/chunks.jsonl", chunks)
            write_jsonl(destination / "candidates.jsonl", [{**chunks[0], "_evidence_code_id": "candidate"},
                                                           {**chunks[0], "chunk_id": "absent", "_evidence_code_id": "missing"}])
            retriever = MagicMock(fingerprint="fixture")
            retriever.build.return_value = {"embedded": 5}
            retriever.retrieve_candidates.return_value = chunks
            with patch("training.source_expansion.ROOT", root), patch("src.retriever.HybridRetriever", return_value=retriever) as constructor, \
                    patch.dict(os.environ, {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}):
                report = retrieval_preflight(destination)
                self.assertEqual(report["passing_code_examples"], 1)
                self.assertEqual(report["passing_task_slots_upper_bound"], 5)
                self.assertEqual(constructor.call_args.args[0].root, destination)
                self.assertEqual(IntegrationSettings(root=destination).cache, root / "data/cache")
                with self.assertRaises(FileExistsError):
                    retrieval_preflight(destination)
            self.assertEqual((root / "data/chroma_db/fixture").read_text(encoding="utf-8"), "active index")

    def test_integration_archive_only_retains_selected_docs_and_license(self) -> None:
        from training.source_expansion import archive_documents

        stream = io.BytesIO()
        with zipfile.ZipFile(stream, "w") as archive:
            archive.writestr("repository/LICENSE", "Fixture license")
            archive.writestr("repository/docs/concepts/models.md", "# Models\n")
            archive.writestr("repository/docs/changelog.md", "Not selected")
            archive.writestr("repository/.gitignore", "Not selected")
            archive.writestr("repository/package/run.py", "raise RuntimeError('never execute')")
        self.assertEqual(set(archive_documents(stream.getvalue(), "pydantic")), {"LICENSE", "docs/concepts/models.md"})
        with zipfile.ZipFile(stream, "a") as archive:
            archive.writestr("repository/../escape.md", "Unsafe")
        with self.assertRaisesRegex(ValueError, "Unsafe"):
            archive_documents(stream.getvalue(), "pydantic")

    def test_integration_chunks_preserve_code_and_source_provenance(self) -> None:
        from training.source_expansion import document_chunks
        from src.generator import select_evidence_answers

        code = 'from pydantic import BaseModel\n\nclass Input(BaseModel):\n    value: int\n'
        original = '# Models\n\nDeclare a typed input model for validation.\n\n```python {test="skip"}\n' + code + '```\n'
        chunks = document_chunks("pydantic", {"docs/concepts/models.md": original}, "a" * 40)
        self.assertTrue(any(code in chunk["content"] for chunk in chunks))
        self.assertEqual(chunks[0]["source_url"], "https://docs.pydantic.dev/2.11/concepts/models/")
        self.assertIn("a" * 40, chunks[0]["source_blob_url"])
        self.assertTrue(any(select_evidence_answers(chunk) for chunk in chunks))
        with self.assertRaisesRegex(ValueError, "immutable"):
            document_chunks("pydantic", {}, "main")

    def test_integration_staging_refuses_existing_destination_before_network(self) -> None:
        from training.source_expansion import stage_sources

        with tempfile.TemporaryDirectory() as temporary, patch("training.source_expansion.fetch_bytes") as fetch:
            with self.assertRaises(FileExistsError):
                stage_sources(Path(temporary))
            fetch.assert_not_called()

    def test_coverage_audit_detects_missing_pages_and_companions_without_writes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            settings = Settings(root=Path(temporary))
            directory = settings.raw / "docs/en/docs"
            directory.mkdir(parents=True)
            settings.processed.mkdir(parents=True)
            (settings.raw / "docs_src").mkdir()
            (settings.raw / "docs_src/used.py").write_text("value = 1\n", encoding="utf-8")
            (settings.raw / "docs_src/unused.py").write_text("value = 2\n", encoding="utf-8")
            (settings.raw / "docs_src/__init__.py").write_text("", encoding="utf-8")
            (settings.raw / "docs_src/duplicate.py").write_text("value=1\n", encoding="utf-8")
            (settings.raw / "docs_src/broken.py").write_text("value = missing\n", encoding="utf-8")
            (settings.raw / "docs_src/syntax.py").write_text("value =\n", encoding="utf-8")
            page = directory / "guide.md"
            page.write_text('# Guide\n\nThis example assigns a value.\n\n{* ../../docs_src/used.py *}', encoding="utf-8")
            (directory / "missing.md").write_text("# Missing\n\nNot indexed.", encoding="utf-8")
            resolved, _ = resolve_includes(page.read_text(encoding="utf-8"), page, settings.raw)
            chunks = chunk_document({"source_file": "docs/en/docs/guide.md",
                                     "source_url": "https://fastapi.tiangolo.com/guide/",
                                     "page_title": "Guide",
                                     "content": normalize_markdown(resolved)})
            (settings.processed / "chunks.jsonl").write_text(
                "\n".join(json.dumps(chunk) for chunk in chunks), encoding="utf-8")
            before = {path: path.read_bytes() for path in settings.root.rglob("*") if path.is_file()}
            report = audit_source_coverage(settings)
            self.assertEqual(report["cached_pages"], 2)
            self.assertEqual(report["missing_pages"], ["docs/en/docs/missing.md"])
            self.assertEqual(report["pages_with_chunk_drift"], 1)
            self.assertEqual(report["referenced_companion_python_files"], 1)
            self.assertEqual(report["companion_classification"], {
                "empty_module": 1, "code_already_in_documentation": 1,
                "static_checks_failed": 1, "invalid_python": 1,
                "needs_documentation_and_runtime_review": 1})
            self.assertEqual(report["evidence_inventory"]["active_unique_eligible_code"], 1)
            self.assertEqual(report["evidence_inventory"]["new_eligible_code"], 0)
            self.assertEqual(report["evidence_inventory"]["novel_companion_code_needing_review"], 1)
            self.assertEqual(report["unresolved_includes"], [])
            self.assertEqual(before, {path: path.read_bytes() for path in settings.root.rglob("*") if path.is_file()})
            page.write_text("# Guide\n\nChanged content.", encoding="utf-8")
            changed = audit_source_coverage(settings)
            self.assertEqual(changed["pages_with_chunk_drift"], 2)

    def test_coverage_audit_recovers_evidence_and_identifies_annotated_counterpart(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            settings = Settings(root=Path(temporary))
            directory = settings.raw / "docs/en/docs"
            directory.mkdir(parents=True)
            settings.processed.mkdir(parents=True)
            (settings.raw / "docs_src").mkdir()
            (settings.raw / "docs_src/example_an_py310.py").write_text("value = 1\n", encoding="utf-8")
            (settings.raw / "docs_src/example_py310.py").write_text("value = 2\n", encoding="utf-8")
            (directory / "guide.md").write_text(
                '# Guide\n\nThis example assigns a value.\n\n{* ../../docs_src/example_an_py310.py *}', encoding="utf-8")
            (settings.processed / "chunks.jsonl").write_text("", encoding="utf-8")
            with patch("socket.create_connection", side_effect=AssertionError("Offline audit")):
                report = audit_source_coverage(settings)
            self.assertEqual(report["novel_companions_with_documented_annotated_counterparts"], 1)
            self.assertEqual(report["evidence_inventory"]["new_eligible_code"], 1)
            self.assertEqual(len(report["new_evidence_candidates"]), 1)
            self.assertEqual(report["new_evidence_candidates"][0]["review_status"], "unreviewed_not_training_data")

    def test_coverage_cli_is_offline_and_never_overwrites_report(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "audit.json"
            with patch("sys.argv", ["ingest", "--audit-coverage", "--audit-output", str(output)]), \
                    patch("src.ingest.audit_source_coverage", return_value={"cached_pages": 1}), \
                    patch("src.ingest.load_settings", return_value=Settings(root=Path(temporary))), \
                    patch("src.ingest.ingest", side_effect=AssertionError("Must not ingest")), \
                    patch("src.ingest.validate_urls", side_effect=AssertionError("Must not validate URLs")), \
                    patch("src.ingest.download_source", side_effect=AssertionError("Must not download")), \
                    patch("builtins.print"):
                main()
                original = output.read_bytes()
                with self.assertRaises(FileExistsError):
                    main()
                self.assertEqual(output.read_bytes(), original)

    def test_include_options_and_missing(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "docs_src").mkdir()
            (root / "docs_src/example.py").write_text("first = 1\nsecond = 2\n", encoding="utf-8")
            text, report = resolve_includes("{* ../../docs_src/example.py ln[2:2] hl[2] title[\"example.py\"] *}\n{* missing.py *}", root / "docs/en/docs/example.md", root)
            self.assertEqual(report["resolved"], 1)
            self.assertEqual(len(report["unresolved"]), 1)
            self.assertIn("second = 2", text)
            self.assertNotIn("first = 1", text)
            self.assertNotIn("{*", text)

    def test_path_escape_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _, report = resolve_includes("{* ../../outside.py *}", root / "page.md", root)
            self.assertEqual(report["resolved"], 0)

    def test_dictionary_unpacking_is_not_include(self) -> None:
        text = 'new_dict = {**old_dict, "new": "value"}\n'
        resolved, report = resolve_includes(text, Path("page.md"), Path.cwd())
        self.assertEqual(resolved, text)
        self.assertEqual(report["unresolved"], [])

    def test_new_callouts_cleaned_but_code_preserved(self) -> None:
        text = '/// note | Important\nKeep this.\n///\n```python\ntext = "<!-- preserve -->"\n```'
        cleaned = normalize_markdown(text)
        self.assertNotIn("///", cleaned)
        self.assertIn("Important", cleaned)
        self.assertIn("<!-- preserve -->", cleaned)


    def test_tab_title_does_not_consume_opening_fence_newline(self) -> None:
        code = '```Python\nprint("whole example")\n# comment, not a heading\n```'
        text = '# Guide\n\n//// tab | Python 3.10+\n\n' + code + '\n\n////\n\n## Next\nText'
        cleaned = normalize_markdown(text)
        self.assertIn('Python 3.10+\n\n```Python', cleaned)
        self.assertEqual([section['section'] for section in sections(cleaned)], ['Guide', 'Next'])
        document = {'source_file': 'guide.md', 'source_url': 'https://example.com/guide/', 'content': cleaned}
        self.assertTrue(any(code in chunk['content'] for chunk in chunk_evidence_document(document, 128)))


if __name__ == "__main__":
    unittest.main()