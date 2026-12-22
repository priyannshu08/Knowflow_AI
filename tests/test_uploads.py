import ast
import hashlib
import json
import subprocess
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from packaging.utils import canonicalize_name

from scripts.hub_upload import allowed_files
from scripts.prepare_kaggle import prepare, require_full_run, run_policy, validate_lengths, validate_rows


class UploadTests(unittest.TestCase):
    def test_task_bundle_requires_bound_runtime_review_and_rejects_family_leakage(self) -> None:
        from src.generator import select_evidence_answer
        from training.generate_dataset import EVIDENCE_TASKS_POLICY, evidence_code_id, make_record

        def reviewed(question, value, page, task):
            chunk = {"chunk_id": page, "source_url": page, "section_url": page + "#example",
                     "page_title": "Assignment", "section": "Example",
                     "content": f'Assign the documented value here.\n\n```python\nexample_value = {value}\n```'}
            answer = select_evidence_answer(chunk)
            assert answer is not None
            row = make_record(question, answer, [chunk] * 5, True)
            question_sha = hashlib.sha256(question.encode()).hexdigest()
            row.update({"label_review": "ai-response-reviewed", "review": {"source_sha256": "a" * 64},
                        "generation_policy": EVIDENCE_TASKS_POLICY, "generation_source_url": chunk["section_url"],
                        "split_group": hashlib.sha256(page.encode()).hexdigest(), "evidence_chunk_id": page,
                        "evidence_code_id": evidence_code_id(answer), "task_type": task,
                        "behavior_quote": f"example_value = {value}",
                        "task_review": {"status": "approved", "alignment_verified": True,
                                        "distinct_behavior_verified": True, "runtime_status": "passed",
                                        "reviewed_question_sha256": question_sha, "retrieval_question_sha256": question_sha,
                                        "reviewed_answer_sha256": hashlib.sha256(answer.encode()).hexdigest(),
                                        "runtime_report_sha256": "b" * 64, "retrieval_report_sha256": "c" * 64,
                                        "runtime_versions": {"python": "fixture", "fastapi": "fixture", "pydantic": "fixture"}}})
            return row

        train = reviewed("How is the documented variable initialized?", 1, "https://example.test/first/", "implementation")
        validation = reviewed("What output value is documented for the second example?", 2,
                              "https://example.test/second/", "response_behavior")
        self.assertFalse(validate_rows([train], [validation], [], "smoke")["training_ready"])
        legacy = {key: value for key, value in validation.items() if key != "generation_policy"}
        with self.assertRaisesRegex(ValueError, "mix legacy"):
            validate_rows([train], [legacy], [], "smoke")
        for changes in ({"status": "pending"}, {"runtime_status": "not-run"},
                        {"distinct_behavior_verified": False}, {"alignment_verified": False},
                        {"retrieval_question_sha256": "0" * 64}, {"runtime_report_sha256": "missing"},
                        {"reviewed_answer_sha256": "0" * 64}, {"runtime_versions": {}}):
            invalid = {**train, "task_review": {**train["task_review"], **changes}}
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                validate_rows([invalid], [validation], [], "smoke")
        rewritten = {**train, "question": "How does initialization of this variable work?"}
        with self.assertRaisesRegex(ValueError, "review"):
            validate_rows([rewritten], [validation], [], "smoke")
        duplicate_code = reviewed(validation["question"], 1, "https://example.test/second/", "response_behavior")
        with self.assertRaisesRegex(ValueError, "crosses"):
            validate_rows([train], [duplicate_code], [], "smoke")
        with self.assertRaisesRegex(ValueError, "crosses"):
            validate_rows([train], [{**validation, "split_group": train["split_group"]}], [], "smoke")

    def test_cloud_reviewed_install_uses_hashes_and_rejects_changed_inputs(self) -> None:
        path = Path(__file__).resolve().parents[1] / "training/finetune_qlora.ipynb"
        notebook = json.loads(path.read_text(encoding="utf-8"))
        code = next("".join(cell["source"]) for cell in notebook["cells"]
                    if "".join(cell["source"]).startswith("# 3b."))
        tree = ast.parse(code)
        approved = next(ast.literal_eval(node.value) for node in tree.body
                        if isinstance(node, ast.Assign)
                        and any(isinstance(target, ast.Name) and target.id == "approved_plan" for target in node.targets))
        for scenario in ("valid", "plan", "gpu", "url", "hash"):
            with self.subTest(scenario=scenario), tempfile.TemporaryDirectory() as temporary:
                output = Path(temporary)
                report_path = output / "report.json"
                report = {"install": [{"metadata": {"name": name, "version": release},
                                       "download_info": {"url": f"https://files.pythonhosted.org/{name}.whl",
                                                         "archive_info": {"hashes": {"sha256": "a" * 64}}}}
                                      for name, release in approved.items()]}
                if scenario == "url":
                    report["install"][0]["download_info"]["url"] = "https://example.com/package.whl"
                if scenario == "hash":
                    report["install"][0]["download_info"]["archive_info"]["hashes"]["sha256"] = "invalid"
                report_path.write_text(json.dumps(report), encoding="utf-8")
                installed = {"torch": "changed" if scenario == "gpu" else "2.11.0+cu130",
                             "peft": "0.21.2", "accelerate": "1.15.0"}

                def install(command, **kwargs):
                    self.assertTrue(kwargs["check"])
                    if "install" in command:
                        for flag in ("--no-deps", "--require-hashes", "--only-binary=:all:", "--no-index"):
                            self.assertIn(flag, command)
                        requirements = (output / "reviewed-wheel-requirements.txt").read_text(encoding="utf-8").splitlines()
                        self.assertEqual(len(requirements), 13)
                        self.assertTrue(all("--hash=sha256:" in line for line in requirements))
                        installed.update(approved)
                    else:
                        self.assertIn("check", command)

                namespace = {"FREE_GPU_CONFIRMED": True, "OUTPUT_DIR": output,
                             "sys": SimpleNamespace(platform="linux", executable="cloud-python"),
                             "json": json, "subprocess": subprocess, "report_path": report_path,
                             "canonicalize_name": canonicalize_name,
                             "planned": {} if scenario == "plan" else approved.copy(),
                             "protected": {"torch": "2.11.0+cu130"}}
                with patch("importlib.metadata.version", side_effect=installed.__getitem__), patch("subprocess.run", side_effect=install) as runner, patch("subprocess.check_output", return_value="mock environment\n"):
                    with self.assertRaises(RuntimeError if scenario == "valid" else AssertionError):
                        exec(compile(tree, "<cloud-install>", "exec"), namespace)
                    self.assertEqual(runner.call_count, 2 if scenario == "valid" else 0)

    def test_cloud_dependency_preflight_never_installs_or_replaces_gpu_stack(self) -> None:
        path = Path(__file__).resolve().parents[1] / "training/finetune_qlora.ipynb"
        notebook = json.loads(path.read_text(encoding="utf-8"))
        code = next("".join(cell["source"]) for cell in notebook["cells"]
                    if "".join(cell["source"]).startswith("# 3."))
        packages = [SimpleNamespace(metadata={"Name": "torch"}, version="2.11.0+cu130")]
        for name, error, message in [("unsloth", RuntimeError, "PREFLIGHT ONLY"),
                                     ("torch", AssertionError, "GPU packages"),
                                     ("triton", AssertionError, "GPU packages"),
                                     ("nvidia-cublas", AssertionError, "GPU packages")]:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as temporary:
                output = Path(temporary)

                def resolve(command, **kwargs):
                    self.assertIn("--dry-run", command)
                    self.assertIn("--only-binary=:all:", command)
                    self.assertEqual(kwargs, {"check": True, "timeout": 300})
                    self.assertIn("torch==2.11.0+cu130", (output / "gpu-constraints.txt").read_text(encoding="utf-8"))
                    report = {"install": [{"metadata": {"name": name, "version": "2026.11.3"}}]}
                    (output / "dependency-dry-run.json").write_text(json.dumps(report), encoding="utf-8")

                with patch("importlib.metadata.distributions", return_value=packages), patch("subprocess.run", side_effect=resolve) as runner:
                    import subprocess

                    namespace = {"FREE_GPU_CONFIRMED": True, "OUTPUT_DIR": output,
                                 "sys": SimpleNamespace(platform="linux", executable="cloud-python"),
                                 "json": json, "subprocess": subprocess}
                    with self.assertRaisesRegex(error, message):
                        exec(compile(code, "<cloud-dependencies>", "exec"), namespace)
                    self.assertEqual(runner.call_count, 1)

    def test_kaggle_bundle_only_contains_explicit_files(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = root / "reviewed"
            for folder in (dataset, root / "data/processed", root / "eval", root / "scripts", root / "training"):
                folder.mkdir(parents=True, exist_ok=True)
            base = {"development_sample": False, "label_review": "ai-response-reviewed",
                    "review": {"source_sha256": "a" * 64}, "answerable": True, "context_chunks": [{}] * 5,
                    "messages": [{"role": role, "content": "fixture"} for role in ("system", "user", "assistant")]}
            for name, question in [("train.jsonl", "How do dependencies work?"), ("validation.jsonl", "Explain response headers.")]:
                (dataset / name).write_text(json.dumps({**base, "question": question}), encoding="utf-8")
            (root / "data/processed/calibration.jsonl").write_text("", encoding="utf-8")
            (root / "eval/eval_questions.json").write_text("[]", encoding="utf-8")
            (root / "scripts/prepare_kaggle.py").write_text("fixture = True", encoding="utf-8")
            (root / "training/finetune_qlora.ipynb").write_text("{}", encoding="utf-8")
            (root / ".env").write_text("PRIVATE_SENTINEL", encoding="utf-8")
            destination = root / "bundle"
            with patch("src.generator.validate_response", return_value=(True, "fixture")):
                prepare(root, destination, "smoke", dataset)
                with self.assertRaises(FileExistsError):
                    prepare(root, destination, "smoke", dataset)
            with zipfile.ZipFile(destination / "knowflow-data.zip") as archive:
                self.assertEqual(set(archive.namelist()), {"train.jsonl", "validation.jsonl", "calibration.jsonl",
                                                         "eval_questions.json", "prepare_kaggle.py", "bundle_manifest.json"})
                self.assertTrue(all(b"PRIVATE_SENTINEL" not in archive.read(name) for name in archive.namelist()))

    def test_cloud_notebook_parses_and_blocks_unconfirmed_runs_and_smoke_export(self) -> None:
        path = Path(__file__).resolve().parents[1] / "training/finetune_qlora.ipynb"
        notebook = json.loads(path.read_text(encoding="utf-8"))
        codes = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
        for code in codes:
            ast.parse(code)
        configuration = ast.parse(next(code for code in codes if code.startswith("# 10.")))
        config_call = next(node for node in ast.walk(configuration)
                           if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                           and node.func.id == "SFTConfig")
        keywords = {keyword.arg: keyword.value for keyword in config_call.keywords}
        self.assertIn("max_length", keywords)
        self.assertNotIn("max_seq_length", keywords)
        self.assertEqual(ast.unparse(keywords["max_steps"]), "policy['max_steps']")
        with self.assertRaisesRegex(AssertionError, "free Kaggle GPU quota"):
            exec(compile(codes[0], "<cloud-preflight>", "exec"), {})
        merge = next(code for code in codes if code.startswith("# 16."))
        with self.assertRaisesRegex(ValueError, "merge/export is disabled"):
            exec(compile(merge, "<cloud-merge>", "exec"), {"require_full_run": require_full_run, "RUN_MODE": "smoke"})

    def test_kaggle_smoke_is_bounded_and_cannot_export(self) -> None:
        self.assertEqual(run_policy("smoke")["max_steps"], 5)
        self.assertEqual(run_policy("full")["minimum_total"], 900)
        self.assertEqual(run_policy("full")["minimum_train"], 700)
        self.assertEqual(run_policy("full")["minimum_validation"], 50)
        validate_lengths(1, 1, "smoke")
        with self.assertRaises(ValueError):
            validate_lengths(8, 2, "full")
        with self.assertRaises(ValueError):
            require_full_run("smoke")
        require_full_run("full")
        with self.assertRaises(ValueError):
            run_policy("anything")

    def test_kaggle_small_reviewed_set_is_smoke_only(self) -> None:
        base = {"development_sample": False, "label_review": "ai-response-reviewed",
                "review": {"source_sha256": "a" * 64}, "answerable": True, "context_chunks": [{}] * 5,
                "messages": [{"role": role, "content": "fixture"} for role in ("system", "user", "assistant")]}
        train = [{**base, "question": "How do I declare dependency injection?"}]
        validation = [{**base, "question": "Explain response headers."}]
        self.assertFalse(validate_rows(train, validation, [], "smoke")["training_ready"])
        with self.assertRaises(ValueError):
            validate_rows(train, validation, [], "full")
        with self.assertRaises(ValueError):
            validate_rows(train, train, [], "smoke")
        with self.assertRaises(ValueError):
            validate_rows(train, validation, [{"question": train[0]["question"]}], "smoke")
        with self.assertRaises(ValueError):
            validate_rows([{**train[0], "label_review": "ai-review-required"}], validation, [], "smoke")
        with self.assertRaises(ValueError):
            validate_rows([{**train[0], "development_sample": True}], validation, [], "smoke")

    def test_only_explicit_model_files_selected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            for name in ("weights.gguf", "manifest.json", ".env", "feedback.db", "secret.txt"):
                (folder / name).write_text("test", encoding="utf-8")
            self.assertEqual({path.name for path in allowed_files(folder, "model")}, {"weights.gguf", "manifest.json"})