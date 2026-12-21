"""Stage version-pinned official integration documentation without changing the active corpus."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import shutil
import urllib.request
import zipfile
from importlib.metadata import version
from pathlib import Path, PurePosixPath
from typing import Any

from src.chunking import chunk_evidence_document, sections
from src.config import ROOT, Settings
from src.ingest import normalize_markdown
from src.utils import read_jsonl, sha256_file, write_json, write_jsonl
from training.generate_dataset import (TASK_TYPES, prepare_answer_request, reserved_section_urls,
                                       select_budgeted_chunks, task_generation_candidates, used_code_tasks)

SOURCES = {
    "pydantic": {"repository": "pydantic/pydantic", "tag_prefix": "v", "site": "https://docs.pydantic.dev/2.11/"},
    "starlette": {"repository": "encode/starlette", "tag_prefix": "", "site": "https://www.starlette.io/"},
}
STARLETTE_TOPICS = {"applications", "routing", "requests", "responses", "middleware", "websockets",
                    "exceptions", "lifespan", "background", "staticfiles", "templates", "testclient",
                    "authentication", "schemas", "threadpool", "config", "database", "server-push"}
MAX_ARCHIVE_BYTES = 32 * 1024 * 1024


class IntegrationSettings(Settings):
    @property
    def processed(self) -> Path:
        return self.root / "processed"

    @property
    def cache(self) -> Path:
        return ROOT / "data/cache"


def staged_settings(destination: Path) -> IntegrationSettings:
    destination = destination.resolve()
    if destination == ROOT.resolve():
        raise ValueError("Expanded sources must remain separate from the active project")
    manifest = json.loads((destination / "report.json").read_text(encoding="utf-8"))
    preflight = json.loads((destination / "retrieval_preflight.json").read_text(encoding="utf-8"))
    if manifest.get("status") != "staged_not_promoted" or preflight.get("status") != "heading_preflight_only":
        raise ValueError("A staged and preflighted source experiment is required")
    if sha256_file(destination / "processed/chunks.jsonl") != preflight.get("chunks_sha256"):
        raise ValueError("Expanded corpus changed after retrieval preflight")
    if sha256_file(ROOT / "data/processed/chunks.jsonl") != manifest.get("active_corpus_sha256"):
        raise ValueError("Active corpus changed after expansion; create a new experiment")
    if any(manifest["sources"][source]["version"] != version(source) for source in SOURCES):
        raise ValueError("Runtime versions differ from the pinned integration sources")
    if not (destination / "data/chroma_db").is_dir():
        raise ValueError("Expanded retrieval index is missing")
    return IntegrationSettings(root=destination, use_reranker=False)


def retrieval_preflight(destination: Path) -> dict[str, Any]:
    from src.retriever import HybridRetriever

    output = destination / "retrieval_preflight.json"
    if output.exists():
        raise FileExistsError("Retrieval preflight already exists; preserve the original result")
    manifest_path = destination / "report.json"
    if not manifest_path.is_file() or destination.resolve() == ROOT.resolve():
        raise ValueError("A separate staged source experiment is required")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "staged_not_promoted":
        raise ValueError("Unrecognized source experiment")
    if os.getenv("HF_HUB_OFFLINE") != "1" or os.getenv("TRANSFORMERS_OFFLINE") != "1":
        raise ValueError("Preflight requires cached models and explicit Hugging Face offline mode")
    index = destination / "data/chroma_db"
    if not index.exists():
        shutil.copytree(ROOT / "data/chroma_db", index)
    retriever = HybridRetriever(IntegrationSettings(root=destination, use_reranker=False))
    built = retriever.build()
    candidates = read_jsonl(destination / "candidates.jsonl")
    measurements = []
    probes = {}
    for candidate in candidates:
        question = f"{candidate['page_title']}: {candidate['section']}"
        if question not in probes:
            selected = select_budgeted_chunks(question, retriever.retrieve_candidates(question, 5))
            probes[question] = selected
        selected = probes[question]
        source_found = any(chunk["chunk_id"] == candidate["chunk_id"] for chunk in selected)
        fits = prepare_answer_request(question, selected, True, 7600) is not None
        measurements.append({"chunk_id": candidate["chunk_id"], "code_id": candidate["_evidence_code_id"],
                             "source_project": candidate.get("source_project", "fastapi"), "probe": question,
                             "source_found": source_found, "context_fits": fits,
                             "passed": source_found and fits,
                             "retrieved_chunk_ids": [chunk["chunk_id"] for chunk in selected]})
    passed = sum(item["passed"] for item in measurements)
    report = {"status": "heading_preflight_only", "index_build": built,
              "corpus_fingerprint": retriever.fingerprint,
              "chunks_sha256": sha256_file(destination / "processed/chunks.jsonl"),
              "candidate_examples": len(candidates), "passing_code_examples": passed,
              "passing_task_slots_upper_bound": passed * len(TASK_TYPES),
              "results_by_project": {project: {"candidates": sum(item["source_project"] == project for item in measurements),
                                                "passed": sum(item["source_project"] == project and item["passed"] for item in measurements)}
                                     for project in ("fastapi", *SOURCES)},
              "model_api_calls": 0, "reviewed_rows_added": 0, "measurements": measurements,
              "limitations": "Heading probes are not actual generated questions, runtime checks or answer-quality evaluation. Every final question must be retrieved again."}
    write_json(output, report)
    return report


def selected_document(source: str, path: str) -> bool:
    relative = PurePosixPath(path)
    if relative.suffix != ".md":
        return False
    if source == "pydantic":
        return relative.parts[:2] == ("docs", "concepts")
    if source == "starlette":
        return relative.parent == PurePosixPath("docs") and relative.stem in STARLETTE_TOPICS
    raise ValueError("Only official Pydantic and Starlette integration sources are supported")


def archive_documents(archive_bytes: bytes, source: str) -> dict[str, str]:
    if len(archive_bytes) > MAX_ARCHIVE_BYTES:
        raise ValueError("Source archive exceeds the download limit")
    documents = {}
    total = 0
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
        for entry in archive.infolist():
            path = PurePosixPath(entry.filename)
            if path.is_absolute() or ".." in path.parts or "\\" in entry.filename:
                raise ValueError("Unsafe source archive path")
            relative = PurePosixPath(*path.parts[1:])
            name = relative.as_posix()
            if entry.is_dir() or not (selected_document(source, name) or name in {"LICENSE", "LICENSE.md"}):
                continue
            if name in documents:
                raise ValueError("Duplicate source archive member")
            total += entry.file_size
            if total > MAX_ARCHIVE_BYTES:
                raise ValueError("Selected source text exceeds the extraction limit")
            documents[name] = archive.read(entry).decode("utf-8")
    if not any(name in documents for name in ("LICENSE", "LICENSE.md")):
        raise ValueError("Official source license must be retained")
    if not any(selected_document(source, name) for name in documents):
        raise ValueError("Archive contains no selected integration documentation")
    return documents


def document_chunks(source: str, documents: dict[str, str], revision: str) -> list[dict[str, Any]]:
    if source not in SOURCES or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Source identity requires an official repository and immutable revision")
    chunks = []
    for name, original in sorted(documents.items()):
        if not selected_document(source, name):
            continue
        content = re.sub(r"(?m)^([ \t]*)```(?:python|Python)(?:[ \t]+[^\n]*)?[ \t]*$", r"\1```python", original)
        content = normalize_markdown(content)
        before = re.findall(r"```(?:python|Python)[^\n]*\n(.*?)```", original, re.DOTALL)
        after = re.findall(r"```python[^\n]*\n(.*?)```", content, re.DOTALL)
        if before != after:
            raise ValueError("Documentation normalization changed Python example bodies")
        parsed = sections(content)
        title = next((section["section"] for section in parsed if section["heading_path"]), PurePosixPath(name).stem)
        page = PurePosixPath(name).relative_to("docs").with_suffix("").as_posix()
        page = page.removesuffix("index") if PurePosixPath(name).stem == "index" else page + "/"
        document = {"page_title": title, "source_file": source + "/" + name,
                    "source_url": SOURCES[source]["site"] + page, "content": content,
                    "source_project": source, "source_revision": revision,
                    "source_blob_url": f"https://github.com/{SOURCES[source]['repository']}/blob/{revision}/{name}",
                    "source_document_sha256": hashlib.sha256(original.encode("utf-8")).hexdigest(),
                    "scope_review": "FastAPI integration relevance pending", "included_sources": []}
        chunks.extend(chunk_evidence_document(document))
    return chunks


def fetch_bytes(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "KnowFlow-AI-read-only"})
    with urllib.request.urlopen(request, timeout=60) as response:
        content = response.read(MAX_ARCHIVE_BYTES + 1)
    if len(content) > MAX_ARCHIVE_BYTES:
        raise ValueError("Source response exceeds the download limit")
    return content


def stage_sources(destination: Path) -> dict[str, Any]:
    if destination.exists():
        raise FileExistsError("Use a new isolated destination; source experiments are never overwritten")
    installed = {name: version(name) for name in SOURCES}
    if not installed["pydantic"].startswith("2.11."):
        raise ValueError("Review the versioned Pydantic documentation URL before changing runtime series")
    manifests = {}
    staged = {}
    chunks = read_jsonl(ROOT / "data/processed/chunks.jsonl")
    original_count = len(chunks)
    if not original_count:
        raise ValueError("Existing FastAPI corpus is required")
    for source, configuration in SOURCES.items():
        tag = configuration["tag_prefix"] + installed[source]
        metadata = json.loads(fetch_bytes(f"https://api.github.com/repos/{configuration['repository']}/commits/{tag}"))
        revision = metadata["sha"]
        if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError("Could not resolve an immutable source revision")
        archive_url = f"https://codeload.github.com/{configuration['repository']}/zip/{revision}"
        archive_bytes = fetch_bytes(archive_url)
        documents = archive_documents(archive_bytes, source)
        additions = document_chunks(source, documents, revision)
        staged[source] = documents
        manifests[source] = {"version": installed[source], "revision": revision, "archive_url": archive_url,
                             "archive_sha256": hashlib.sha256(archive_bytes).hexdigest(),
                             "selected_pages": sum(selected_document(source, name) for name in documents),
                             "chunks": len(additions),
                             "document_hashes": {name: hashlib.sha256(content.encode("utf-8")).hexdigest()
                                                 for name, content in documents.items()}}
        chunks.extend(additions)
    candidates, groups = task_generation_candidates(chunks, reserved_section_urls(), 0, 7600)
    previous = [row for path in (ROOT / "data/processed").rglob("fastapi_qa.jsonl") for row in read_jsonl(path)]
    blocked, used = used_code_tasks(previous)
    candidates = [chunk for chunk in candidates if chunk["_evidence_code_id"] not in blocked
                  and set(TASK_TYPES) - used.get(chunk["_evidence_code_id"], set())]
    report = {"status": "staged_not_promoted", "sources": manifests, "original_chunks": original_count,
              "combined_chunks": len(chunks), "corpus_groups": len(set(groups.values())),
              "eligible_code_examples": len(candidates),
              "eligible_examples_by_project": {source: sum(chunk.get("source_project", "fastapi") == source for chunk in candidates)
                                                for source in ("fastapi", *SOURCES)},
              "task_slots_upper_bound": sum(len(set(TASK_TYPES) - used.get(chunk["_evidence_code_id"], set())) for chunk in candidates),
              "active_corpus_sha256": sha256_file(ROOT / "data/processed/chunks.jsonl"),
              "model_api_calls": 0, "reviewed_rows_added": 0, "retrieval_checked": False,
              "runtime_verified": False, "citation_urls_verified": False,
              "limitations": ["Selected topics still require per-question FastAPI integration relevance review.",
                              "Task slots are a ceiling, not supported or reviewed questions.",
                              "No index, calibration, application or active dataset is changed.",
                              "Starlette website URLs are not version pinned; immutable source URLs and hashes are retained."]}
    destination.mkdir(parents=True, exist_ok=False)
    for source, documents in staged.items():
        for name, content in documents.items():
            path = destination / "raw" / source / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8", newline="")
    write_jsonl(destination / "processed/chunks.jsonl", chunks)
    write_jsonl(destination / "candidates.jsonl", candidates)
    write_json(destination / "report.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/experiments/official-integrations-v1")
    parser.add_argument("--preflight", action="store_true", help="Build an isolated index using cached embeddings and run heading probes offline")
    arguments = parser.parse_args()
    report = retrieval_preflight(arguments.output_dir) if arguments.preflight else stage_sources(arguments.output_dir)
    print(json.dumps({key: value for key, value in report.items() if key not in {"sources", "measurements"}}, indent=2))


if __name__ == "__main__":
    main()