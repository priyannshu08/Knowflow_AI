"""Offline, isolated comparison of whole-example chunks against cached failures."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import socket
import tempfile
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from eval import calibrate
from src.api_client import request_token_bound, structured_response_format
from src.chunking import chunk_evidence_document
from src.config import ROOT, Settings, load_settings
from src.ingest import ingest
from src.generator import build_messages
from src.retriever import HybridRetriever
from src.utils import digest, read_jsonl, sha256_file, write_json, write_jsonl
from training import generate_dataset as dataset

TARGET_BYTES = 1200
OUTPUT = ROOT / "data/experiments/evidence1200-v2"


class ExperimentSettings(Settings):
    @property
    def raw(self) -> Path:
        return ROOT / "data/raw/fastapi_docs"


def select_budgeted_chunks(question: str, candidates: list[dict[str, Any]],
                           token_limit: int = 7600) -> list[dict[str, Any]]:
    return dataset.select_budgeted_chunks(question, candidates, token_limit)


def measure(retriever: HybridRetriever, case: dict[str, Any]) -> dict[str, Any]:
    chunks = retriever.retrieve_top_k(case["question"], 5)
    prepared = dataset.prepare_answer_request(case["question"], chunks, True, 10**9)
    if prepared is None or len(chunks) != 5:
        raise ValueError("Experiment requires five complete retrieved chunks")
    bound = request_token_bound(*prepared)
    ranks = [rank for rank, chunk in enumerate(chunks, 1) if chunk["section_url"] == case["source_section_url"]]
    source_code = any(chunk["section_url"] == case["source_section_url"] and "```python" in chunk["content"]
                      for chunk in chunks)
    return {**case, "request_bound": bound, "source_rank": min(ranks) if ranks else None,
            "source_found": bool(ranks), "fits": bound <= 7600,
            "fits_and_source_found": bound <= 7600 and bool(ranks),
            "fits_and_source_python": bound <= 7600 and source_code,
            "chunks": [{"chunk_id": chunk["chunk_id"], "section_url": chunk["section_url"],
                        "bytes": len(chunk["content"].encode("utf-8")),
                        "dense_similarity": chunk["dense_similarity"]} for chunk in chunks]}


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {"questions": len(rows), **{field: sum(row[field] for row in rows) for field in
            ("source_found", "fits", "fits_and_source_found", "fits_and_source_python")},
            "mean_request_bound": sum(row["request_bound"] for row in rows) / max(1, len(rows))}


def replay_cases(retriever: HybridRetriever, settings: Settings) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    active = ROOT / "data/processed/preflight_batch_trial"
    run = json.loads((active / "generation_run_0064_0070.json").read_text(encoding="utf-8"))
    cases: list[dict[str, Any]] = []
    sources: dict[str, dict[str, Any]] = {}
    original_prepare = dataset.prepare_question_batch

    def remember_source(chunk: dict[str, Any], negative: bool, batch: int, token_limit: int) -> Any:
        messages = original_prepare(chunk, negative, batch, token_limit)
        if messages is not None:
            sources[digest(messages)] = chunk
        return messages

    def cached_generate(messages: list[dict[str, str]], max_tokens: int = 256,
                        *, response_schema: dict[str, Any] | None = None) -> str:
        identity: list[Any] = ["groq", "openai/gpt-oss-120b", messages, max_tokens]
        identity.extend(["v1-temperature0"] if response_schema is None else
                        ["v2-json-schema-temperature0", structured_response_format(response_schema)])
        path = ROOT / "data/cache/api/groq" / (digest(identity) + ".json")
        if not path.exists():
            raise RuntimeError("Offline replay reached first uncached request")
        body = json.loads(path.read_text(encoding="utf-8"))
        assert body["choices"][0]["finish_reason"] == "stop"
        text = body["choices"][0]["message"]["content"]
        if response_schema is not None:
            source = sources[digest(messages)]
            for proposal in dataset.parse_batch(text, structured=True):
                assert proposal["answerable"] is True
                cases.append({"question": proposal["question"], "source_section_url": source["section_url"],
                              "group": "latest_cached_run", "proposal_cache": path.relative_to(ROOT).as_posix()})
        return text

    client = SimpleNamespace(maximum_request_tokens=7600, model="openai/gpt-oss-120b",
                             generate=cached_generate, close=lambda: None)
    with tempfile.TemporaryDirectory() as temporary:
        destination = Path(temporary)
        dataset.save_splits(read_jsonl(active / "fastapi_qa.jsonl"), destination)
        write_json(destination / "generation_progress.json", run["initial_progress"])
        with patch.object(dataset, "load_settings", return_value=settings), \
                patch.object(dataset, "HybridRetriever", return_value=retriever), \
                patch.object(dataset, "FreeAPIClient", return_value=client), \
                patch.object(dataset, "prepare_question_batch", side_effect=remember_source):
            try:
                dataset.generate(target=1000, max_batches=40, destination=destination)
            except RuntimeError as error:
                if str(error) != "Offline replay reached first uncached request":
                    raise
        replay = json.loads((destination / "generation_report.json").read_text(encoding="utf-8"))
    assert replay["skipped"] == run["generation_report"]["skipped"], "Replay diverged from saved run"
    assert replay["new_records"] == 0 and len(cases) == 20
    older = json.loads((ROOT / "data/processed/structured_batch_trial/offline_context_review.json").read_text(encoding="utf-8"))
    for group in older["groups"]:
        cases.extend({"question": row["question"], "source_section_url": group["source_section_url"],
                      "group": "earlier_cached_questions"} for row in group["questions"])
    calibration_rows = read_jsonl(ROOT / "data/processed/calibration.jsonl")
    fit_ids = json.loads((ROOT / "data/processed/calibration_thresholds.json").read_text(encoding="utf-8"))["fit_ids"]
    probes = [row for row in calibration_rows if row["answerable"] and row["id"] in fit_ids][:12]
    cases.extend({"question": row["question"], "source_section_url": row["source_url"],
                  "group": "development_heading_probes"} for row in probes)
    return cases, replay


def run() -> dict[str, Any]:
    settings = load_settings()
    if OUTPUT.exists():
        raise FileExistsError("Experiment already exists; preserve its artifacts and use its report")
    protected_paths = {ROOT / ".env"}
    for directory in (settings.processed, settings.cache / "api", ROOT / "data/chroma_db"):
        protected_paths.update(path for path in directory.rglob("*") if path.is_file())
    protected = {path: sha256_file(path) for path in protected_paths}
    OUTPUT.mkdir(parents=True)
    try:
        with patch.dict(os.environ, {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                                     "HF_DATASETS_OFFLINE": "1", "ANONYMIZED_TELEMETRY": "False"}), \
                patch.object(socket.socket, "connect", side_effect=RuntimeError("Network disabled for offline experiment")), \
                patch("src.api_client.httpx.post", side_effect=AssertionError("No live API requests authorized")):
            from sentence_transformers import SentenceTransformer
            import torch

            torch.set_num_threads(2)
            encoder = SentenceTransformer(settings.embedding_model, device="cpu",
                                          cache_folder=str(settings.cache / "embeddings"), local_files_only=True)
            baseline_settings = ExperimentSettings(root=OUTPUT / "baseline", use_reranker=False)
            compact_settings = ExperimentSettings(root=OUTPUT / "compact", use_reranker=False)
            write_jsonl(baseline_settings.processed / "chunks.jsonl", read_jsonl(settings.processed / "chunks.jsonl"))
            shutil.copytree(ROOT / "data/chroma_db", baseline_settings.root / "data/chroma_db")
            for name in ("fastapi_qa.jsonl", "pilot/fastapi_qa.jsonl"):
                write_jsonl(baseline_settings.processed / name, read_jsonl(settings.processed / name))
            baseline = HybridRetriever(baseline_settings)
            baseline._encoder = encoder
            cases, replay = replay_cases(baseline, baseline_settings)
            write_jsonl(OUTPUT / "cases.jsonl", cases)
            baseline_rows = [measure(baseline, case) for case in cases]
            write_jsonl(OUTPUT / "baseline_measurements.jsonl", baseline_rows)

            documents: list[dict[str, Any]] = []

            def compact_document(document: dict[str, Any], size: int, overlap: int) -> list[dict[str, Any]]:
                documents.append(document)
                return chunk_evidence_document(document, TARGET_BYTES)

            with patch("src.ingest.chunk_document", side_effect=compact_document):
                chunks, ingestion = ingest(compact_settings)
            assert ingestion["unresolved"] == []
            code_pattern = re.compile(r"^```python[^\n]*\n(.*?)^```[ \t]*$", re.MULTILINE | re.DOTALL)
            original_blocks = Counter((document["source_file"], code.strip()) for document in documents
                                      for code in code_pattern.findall(document["content"]))
            compact_blocks = Counter((chunk["source_file"], code.strip()) for chunk in chunks
                                     for code in code_pattern.findall(chunk["content"]))
            assert original_blocks == compact_blocks, "Python examples changed during experimental chunking"
            compact = HybridRetriever(compact_settings)
            compact._encoder = encoder
            print(f"Building isolated compact index: {len(chunks)} chunks", flush=True)
            build = compact.build()
            compact_rows = [measure(compact, case) for case in cases]
            write_jsonl(OUTPUT / "compact_measurements.jsonl", compact_rows)
            calibration_rows = read_jsonl(settings.processed / "calibration.jsonl")
            write_jsonl(compact_settings.processed / "calibration.jsonl", calibration_rows)
            with patch.object(calibrate, "load_settings", return_value=compact_settings), \
                    patch.object(calibrate, "HybridRetriever", return_value=compact):
                thresholds = calibrate.calibrate(calibration_rows)
            prior_thresholds = json.loads((settings.processed / "calibration_thresholds.json").read_text(encoding="utf-8"))
            assert thresholds["fit_ids"] == prior_thresholds["fit_ids"]
            assert thresholds["validation_ids"] == prior_thresholds["validation_ids"]
            groups = sorted({case["group"] for case in cases})
            report = {
                "policy": "evidence1200-v2", "target_bytes": TARGET_BYTES,
                "fixed_before_measurement": True, "live_api_calls": 0, "production_promoted": False,
                "replayed_generation_report": replay,
                "baseline_fingerprint": baseline.fingerprint, "compact_fingerprint": compact.fingerprint,
                "baseline_chunks": len(baseline.chunks), "compact_chunks": len(chunks),
                "intact_python_blocks": sum(original_blocks.values()),
                "oversized_whole_units": sum(len(chunk["content"].encode("utf-8")) > TARGET_BYTES for chunk in chunks),
                "build": build, "ingestion": ingestion,
                "groups": {group: {"baseline": summarize([row for row in baseline_rows if row["group"] == group]),
                                   "compact": summarize([row for row in compact_rows if row["group"] == group])}
                           for group in groups},
                "baseline_calibration": prior_thresholds, "compact_calibration": thresholds,
                "limitations": "Cached failure sample, not the held-out 50-question evaluation or answer-quality evidence. "
                "Source presence, Python fence and fit do not establish relevance or standalone executable examples. "
                "Soft byte target preserves oversized units. BGE can still truncate long examples. "
                "Calibration is isolated, not active; no training rows or production thresholds changed."
            }
            write_json(OUTPUT / "report.json", report)
    finally:
        changed = [path.relative_to(ROOT).as_posix() for path, checksum in protected.items()
                   if not path.exists() or sha256_file(path) != checksum]
        write_json(OUTPUT / "preservation.json", {"protected_files": len(protected), "changed": changed})
        if changed:
            raise RuntimeError("Protected production files changed; inspect preservation.json")
    print(json.dumps({"groups": report["groups"], "compact_calibration": thresholds,
                      "protected_files_unchanged": len(protected)}, indent=2), flush=True)
    return report


class BudgetedRetriever(HybridRetriever):
    def retrieve_top_k(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        if top_k != 5:
            raise ValueError("The experiment requires exactly five chunks")
        return select_budgeted_chunks(query, self.retrieve_candidates(query, top_k))


def budget_measurement(retriever: HybridRetriever, case: dict[str, Any]) -> dict[str, Any]:
    candidates = retriever.retrieve_candidates(case["question"], 5)
    selected = select_budgeted_chunks(case["question"], candidates)
    expected = case["source_section_url"]
    raw_prepared = dataset.prepare_answer_request(case["question"], candidates[:5], True, 10**9)
    raw_bound = request_token_bound(*raw_prepared) if raw_prepared else None
    ordinary = {"fits": raw_bound is not None and raw_bound <= 7600, "request_bound": raw_bound,
                "source_found": any(chunk["section_url"] == expected for chunk in candidates[:5]),
                "source_python": any(chunk["section_url"] == expected and "```python" in chunk["content"] for chunk in candidates[:5])}
    ranks = [rank for rank, chunk in enumerate(candidates, 1) if chunk["section_url"] == expected]
    cheapest = sorted(candidates, key=lambda chunk: len(build_messages(case["question"], [chunk])[1]["content"].encode("utf-8")))
    source_can_fit = False
    for chunk in candidates:
        if chunk["section_url"] == expected:
            companions = [other for other in cheapest if other["chunk_id"] != chunk["chunk_id"]][:4]
            if dataset.prepare_answer_request(case["question"], [chunk] + companions, True, 7600) is not None:
                source_can_fit = True
                break
    prepared = dataset.prepare_answer_request(case["question"], selected, True, 7600)
    return {**case, "ordinary_top5": ordinary,
            "candidate_count": len(candidates), "candidate_source_rank": min(ranks) if ranks else None,
            "candidate_source_found": bool(ranks), "source_can_fit": source_can_fit,
            "selected_count": len(selected), "fits": prepared is not None,
            "request_bound": request_token_bound(*prepared) if prepared else None,
            "source_found": any(chunk["section_url"] == expected for chunk in selected),
            "source_python": any(chunk["section_url"] == expected and "```python" in chunk["content"] for chunk in selected),
            "selected_ranks": [candidates.index(chunk) + 1 for chunk in selected],
            "selected_ids": [chunk["chunk_id"] for chunk in selected],
            "candidates": [{"chunk_id": chunk["chunk_id"], "section_url": chunk["section_url"],
                            "bytes": len(chunk["content"].encode("utf-8")), "rrf_score": chunk["rrf_score"],
                            "dense_similarity": chunk["dense_similarity"]} for chunk in candidates]}


def run_budget_experiment() -> dict[str, Any]:
    settings = load_settings()
    output = ROOT / "data/experiments/budget-selection-v2"
    if output.exists():
        raise FileExistsError("Budget experiment already exists; preserve its artifacts")
    cases = read_jsonl(OUTPUT / "cases.jsonl")
    if len(cases) != 42:
        raise ValueError("Complete the compact-chunk experiment first")
    paths = {ROOT / ".env"}
    for directory in (settings.processed, settings.cache / "api", ROOT / "data/chroma_db", OUTPUT):
        paths.update(path for path in directory.rglob("*") if path.is_file())
    protected = {path: sha256_file(path) for path in paths}
    output.mkdir(parents=True)
    report: dict[str, Any] = {"policy": "five-whole-chunks-max-rrf-under-teacher-bound-v1",
                              "token_limit": 7600, "candidate_depth_per_ranker": 20,
                              "live_api_calls": 0, "production_promoted": False, "variants": {}}
    try:
        with patch.dict(os.environ, {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                                     "ANONYMIZED_TELEMETRY": "False"}), \
                patch.object(socket.socket, "connect", side_effect=RuntimeError("Network disabled for offline experiment")), \
                patch("src.api_client.httpx.post", side_effect=AssertionError("Offline experiment cannot call an API")):
            from sentence_transformers import SentenceTransformer
            import torch

            torch.set_num_threads(2)
            encoder = SentenceTransformer(settings.embedding_model, device="cpu",
                                          cache_folder=str(settings.cache / "embeddings"), local_files_only=True)
            for name in ("baseline", "compact"):
                source = OUTPUT / name
                variant = ExperimentSettings(root=output / name, use_reranker=False)
                write_jsonl(variant.processed / "chunks.jsonl", read_jsonl(source / "data/processed/chunks.jsonl"))
                shutil.copytree(source / "data/chroma_db", variant.root / "data/chroma_db")
                retriever = BudgetedRetriever(variant)
                retriever._encoder = encoder
                corpus_fingerprint = retriever.fingerprint
                retriever.fingerprint = digest([corpus_fingerprint, report["policy"], 7600])
                prior = read_jsonl(OUTPUT / f"{name}_measurements.jsonl")
                rows = []
                for case, before in zip(cases, prior):
                    result = budget_measurement(retriever, case)
                    result["historical_top5_matches"] = ([chunk["chunk_id"] for chunk in result["candidates"][:5]]
                                                         == [chunk["chunk_id"] for chunk in before["chunks"]])
                    assert result["selected_count"] in (0, 5)
                    rows.append(result)
                write_jsonl(output / f"{name}_measurements.jsonl", rows)
                calibration_rows = read_jsonl(settings.processed / "calibration.jsonl")
                write_jsonl(variant.processed / "calibration.jsonl", calibration_rows)
                with patch.object(calibrate, "load_settings", return_value=variant), \
                        patch.object(calibrate, "HybridRetriever", return_value=retriever):
                    thresholds = calibrate.calibrate(calibration_rows)
                active_thresholds = json.loads((settings.processed / "calibration_thresholds.json").read_text(encoding="utf-8"))
                assert thresholds["fit_ids"] == active_thresholds["fit_ids"]
                assert thresholds["validation_ids"] == active_thresholds["validation_ids"]
                groups = {}
                for group in sorted({case["group"] for case in cases}):
                    subset = [row for row in rows if row["group"] == group]
                    groups[group] = {"questions": len(subset), **{field: sum(row[field] for row in subset) for field in
                                     ("candidate_source_found", "source_can_fit", "fits", "source_found", "source_python")},
                                     "joint_source_fit": sum(row["fits"] and row["source_found"] for row in subset),
                                     "joint_python_fit": sum(row["fits"] and row["source_python"] for row in subset),
                                     "ordinary_fits": sum(row["ordinary_top5"]["fits"] for row in subset),
                                     "ordinary_source_found": sum(row["ordinary_top5"]["source_found"] for row in subset),
                                     "ordinary_joint_source_fit": sum(row["ordinary_top5"]["fits"] and row["ordinary_top5"]["source_found"] for row in subset),
                                     "historical_top5_differences": sum(not row["historical_top5_matches"] for row in subset)}
                report["variants"][name] = {"groups": groups, "calibration": thresholds,
                                             "corpus_fingerprint": corpus_fingerprint,
                                             "retrieval_fingerprint": retriever.fingerprint}
                print(json.dumps({"variant": name, "groups": groups,
                                  "validation_dense": thresholds["validation_dense"]}, indent=2), flush=True)
            report["limitations"] = ("Candidate-only, label-blind selection; expected sources are used only for diagnostics, "
                                       "never to choose chunks. Same cached/development cases, not held-out answer evaluation. "
                                       "Ordinary top five and selection are measured on the same candidate pool; differences "
                                       "from historical persisted-index results are recorded rather than hidden. "
                                       "Fit and RRF score are not semantic relevance or correctness. No generation or production promotion.")
            write_json(output / "report.json", report)
    finally:
        changed = [path.relative_to(ROOT).as_posix() for path, checksum in protected.items()
                   if not path.exists() or sha256_file(path) != checksum]
        write_json(output / "preservation.json", {"protected_files": len(protected), "changed": changed})
        if changed:
            raise RuntimeError("Protected files changed; inspect the experiment preservation report")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget-selection", action="store_true", help="Compare label-blind budget selection on both existing corpora")
    arguments = parser.parse_args()
    if arguments.budget_selection:
        run_budget_experiment()
    else:
        run()