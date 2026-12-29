"""Build a reviewed-data-only Kaggle bundle locally; never upload or train."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import shutil
import zipfile
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any


def run_policy(mode: str) -> dict[str, int]:
    if mode not in {"full", "smoke"}:
        raise ValueError("Run mode must be full or smoke")
    if mode == "smoke":
        return {"minimum_total": 2, "minimum_train": 1, "minimum_validation": 1,
                "max_steps": 5, "gradient_accumulation_steps": 1, "interval": 1}
    return {"minimum_total": 900, "minimum_train": 700, "minimum_validation": 50,
            "max_steps": -1, "gradient_accumulation_steps": 8, "interval": 50}


def require_full_run(mode: str) -> None:
    run_policy(mode)
    if mode != "full":
        raise ValueError("Smoke run complete. Save its outputs; merge/export is disabled for smoke adapters.")


def validate_lengths(train_count: int, validation_count: int, mode: str) -> None:
    policy = run_policy(mode)
    if train_count < policy["minimum_train"] or validation_count < policy["minimum_validation"]:
        raise ValueError("Too few complete examples after token filtering; never truncate assistant targets")


def validate_rows(train_rows: list[dict[str, Any]], validation_rows: list[dict[str, Any]],
                  reserved: list[dict[str, Any]], mode: str) -> dict[str, Any]:
    policy = run_policy(mode)
    rows = train_rows + validation_rows
    if not train_rows or not validation_rows or len(rows) < policy["minimum_total"]:
        raise ValueError(f"{mode} requires both splits and at least {policy['minimum_total']} reviewed rows")
    reserved_urls = {row[key] for row in reserved for key in ("source_url", "expected_section_url") if row.get(key)}
    seen = []
    task_policy = "distinct-tasks-per-code-family-splits-v1"
    task_mode = any(row.get("generation_policy") == task_policy for row in rows)
    if task_mode and any(row.get("generation_policy") != task_policy for row in rows):
        raise ValueError("Do not mix legacy exports with task-family data; migrate and review them explicitly")
    split_owners: dict[str, str] = {}
    code_tasks: set[tuple[str, str]] = set()
    for row in rows:
        if row.get("development_sample") is not False:
            raise ValueError("Development samples cannot be used for training or smoke runs")
        if row.get("label_review") not in {"user-response-approved", "ai-response-reviewed"}:
            raise ValueError("Every example needs recorded response review")
        review = row.get("review", {})
        if not isinstance(review, dict) or not re.fullmatch(r"[0-9a-f]{64}", review.get("source_sha256", "")):
            raise ValueError("Missing source-bound review provenance")
        messages = row.get("messages", [])
        if ([message.get("role") for message in messages] != ["system", "user", "assistant"]
                or any(not isinstance(message.get("content"), str) or not message["content"].strip() for message in messages)
                or len(row.get("context_chunks", [])) != 5):
            raise ValueError("Invalid chat roles, content or five-chunk context")
        if not isinstance(row.get("answerable"), bool):
            raise ValueError("Missing answerability label")
        if not row["answerable"] and "Not found in the docs" not in messages[-1]["content"]:
            raise ValueError("Refusal label and answer disagree")
        question = row.get("question", "")
        normalized = " ".join(re.findall(r"[a-z0-9_]+", question.lower()))
        if not normalized:
            raise ValueError("Missing question")
        comparisons = seen + [" ".join(re.findall(r"[a-z0-9_]+", other["question"].lower())) for other in reserved]
        if any(SequenceMatcher(None, normalized, other).ratio() >= 0.85 for other in comparisons):
            raise ValueError("Duplicate question or calibration/evaluation leakage")
        if row.get("generation_source_url") in reserved_urls:
            raise ValueError("Training source overlaps calibration/evaluation sources")
        if task_mode:
            partition = "train" if len(seen) < len(train_rows) else "validation"
            group_tokens = set()
            source = row.get("generation_source_url", "")
            if source:
                page = source.split("#", 1)[0]
                if page in {url.split("#", 1)[0] for url in reserved_urls}:
                    raise ValueError("Task training page overlaps calibration/evaluation sources")
                group_tokens.add("page:" + page)
            code_match = re.search(r"```(?:python|Python)\s*\n(.*?)```", messages[-1]["content"], re.DOTALL)
            code_id = None
            if row["answerable"]:
                if code_match is None:
                    raise ValueError("Task-mode bundles require complete Python evidence for positive rows")
                code = ast.dump(ast.parse(code_match.group(1).strip()), include_attributes=False)
                code_id = hashlib.sha256(json.dumps(code, ensure_ascii=False).encode()).hexdigest()
                group_tokens.add("code:" + code_id)
            if row.get("generation_policy") == task_policy:
                group = row.get("split_group", "")
                if not source or not re.fullmatch(r"[0-9a-f]{64}", group):
                    raise ValueError("Task rows require source and pinned family metadata")
                group_tokens.add("family:" + group)
                if row["answerable"]:
                    task = row.get("task_type")
                    if not isinstance(task, str) or task not in {"implementation", "input_contract", "response_behavior", "configuration", "error_behavior"}:
                        raise ValueError("Unknown task category")
                    if row.get("evidence_code_id") != code_id or code_id is None:
                        raise ValueError("Task code identity differs from the reviewed answer")
                    if (code_id, task) in code_tasks:
                        raise ValueError("Repeated task for one code example")
                    code_tasks.add((code_id, task))
                    quote = row.get("behavior_quote", "")
                    if not isinstance(quote, str) or len(quote.strip()) < 10 or quote not in code_match.group(1):
                        raise ValueError("Task behavior quote does not match evidence")
                    task_review = row.get("task_review", {})
                    if not isinstance(task_review, dict):
                        raise ValueError("Task review must contain recorded verification fields")
                    question_sha = hashlib.sha256(question.encode()).hexdigest()
                    answer_sha = hashlib.sha256(messages[-1]["content"].encode()).hexdigest()
                    if (task_review.get("status") != "approved" or task_review.get("alignment_verified") is not True
                            or task_review.get("distinct_behavior_verified") is not True
                            or task_review.get("runtime_status") != "passed"
                            or task_review.get("reviewed_question_sha256") != question_sha
                            or task_review.get("retrieval_question_sha256") != question_sha
                            or task_review.get("reviewed_answer_sha256") != answer_sha):
                        raise ValueError("Task requires final-question alignment, distinctness, retrieval and runtime review")
                    if any(not re.fullmatch(r"[0-9a-f]{64}", task_review.get(key, ""))
                           for key in ("runtime_report_sha256", "retrieval_report_sha256")):
                        raise ValueError("Task review requires runtime and retrieval report hashes")
                    versions = task_review.get("runtime_versions", {})
                    if not isinstance(versions, dict) or any(not isinstance(versions.get(key), str) or not versions[key].strip()
                           for key in ("python", "fastapi", "pydantic")):
                        raise ValueError("Task runtime versions must be recorded")
                    if not messages[1]["content"].endswith("\n\nQuestion: " + question):
                        raise ValueError("Task question was rewritten without updating the retrieved prompt")
                    evidence_chunks = [chunk for chunk in row["context_chunks"]
                                       if chunk.get("chunk_id") == row.get("evidence_chunk_id")
                                       and chunk.get("section_url") == source]
                    if not evidence_chunks:
                        raise ValueError("Task evidence is missing from final-question retrieval")
                    for chunk in evidence_chunks:
                        for included in chunk.get("included_sources", []):
                            if included.startswith("docs_src/"):
                                family = re.sub(r"(?:_an)?_py3\d+|_non_an(?=\.|/)", "", included)
                                group_tokens.add("source:" + family)
            for token in group_tokens:
                if split_owners.setdefault(token, partition) != partition:
                    raise ValueError("Related page or code family crosses training/validation splits")
        seen.append(normalized)
    return {"mode": mode, "train_rows": len(train_rows), "validation_rows": len(validation_rows),
            "review_labels": sorted({row["label_review"] for row in rows}),
            "training_ready": mode == "full", "quality_improvement_claimed": False}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def prepare(root: Path, destination: Path, mode: str, dataset_dir: Path | None = None) -> dict[str, Any]:
    from src.generator import validate_response

    if destination.exists():
        raise FileExistsError("Choose a new output directory; existing Kaggle bundles are never overwritten")
    sources = ([dataset_dir] if dataset_dir is not None else
               [root / "data/processed/reviewed_budget_trial", root / "data/processed/generated_evidence/reviewed_0122"])
    paths = [folder / name for folder in sources for name in ("train.jsonl", "validation.jsonl")]
    paths += [root / "data/processed/calibration.jsonl", root / "eval/eval_questions.json",
              root / "scripts/prepare_kaggle.py", root / "training/finetune_qlora.ipynb"]
    if any(not path.is_file() or path.is_symlink() for path in paths):
        raise ValueError("Every input must be an existing regular, non-symlink file")
    train_rows = [row for folder in sources for row in load_jsonl(folder / "train.jsonl")]
    validation_rows = [row for folder in sources for row in load_jsonl(folder / "validation.jsonl")]
    reserved = load_jsonl(root / "data/processed/calibration.jsonl")
    reserved += json.loads((root / "eval/eval_questions.json").read_text(encoding="utf-8"))
    report = validate_rows(train_rows, validation_rows, reserved, mode)
    for row in train_rows + validation_rows:
        if not validate_response(row["messages"][-1]["content"], row["context_chunks"])[0]:
            raise ValueError("Reviewed answer no longer matches its recorded source")
    payloads = {name: ("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n").encode("utf-8")
                for name, rows in [("train.jsonl", train_rows), ("validation.jsonl", validation_rows)]}
    for name, path in [("calibration.jsonl", root / "data/processed/calibration.jsonl"),
                       ("eval_questions.json", root / "eval/eval_questions.json"),
                       ("prepare_kaggle.py", root / "scripts/prepare_kaggle.py")]:
        payloads[name] = path.read_bytes()
    report["files"] = {name: hashlib.sha256(content).hexdigest() for name, content in payloads.items()}
    report["notebook_sha256"] = hashlib.sha256(paths[-1].read_bytes()).hexdigest()
    payloads["bundle_manifest.json"] = json.dumps(report, indent=2).encode("utf-8")
    destination.mkdir(parents=True)
    with zipfile.ZipFile(destination / "knowflow-data.zip", "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, content in payloads.items():
            archive.writestr(name, content)
    shutil.copyfile(paths[-1], destination / "finetune_qlora.ipynb")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["smoke", "full"], required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("dist/kaggle"))
    parser.add_argument("--dataset-dir", type=Path)
    arguments = parser.parse_args()
    report = prepare(Path(__file__).resolve().parents[1], arguments.output_dir, arguments.mode, arguments.dataset_dir)
    print(json.dumps(report, indent=2))
    print("Local bundle only; upload manually. No Kaggle job has been started.")