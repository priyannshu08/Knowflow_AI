"""Read-only public archive ingestion. Raw source files are never rewritten."""

from __future__ import annotations

import argparse
import ast
import json
import re
import shutil
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import urlparse

from src.chunking import chunk_document, sections
from src.config import Settings, load_settings
from src.utils import sha256_file, write_json, write_jsonl

INCLUDE = re.compile(r"\{\*\s+([^\n]*?)\s*\*\}")
DOMAIN = "https://fastapi.tiangolo.com/"


def download_source(settings: Settings, revision: str | None = None) -> Path:
    manifest_path = settings.raw / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if revision is None or revision == manifest["revision"]:
            if (settings.raw / "fastapi/openapi/docs.py").exists():
                return settings.raw
            revision = manifest["revision"]
        else:
            raise ValueError("Use a separate data directory for a different source revision")
    if revision is None:
        request = urllib.request.Request("https://api.github.com/repos/fastapi/fastapi/commits/master",
                                         headers={"User-Agent": "KnowFlow-AI-read-only"})
        with urllib.request.urlopen(request, timeout=60) as response:
            revision = json.load(response)["sha"]
    if not re.fullmatch(r"[a-fA-F0-9]{40}", revision):
        raise ValueError("Use an immutable 40-character FastAPI commit SHA")
    settings.raw.mkdir(parents=True, exist_ok=True)
    archive = settings.raw.parent / f"fastapi-{revision}.zip"
    url = f"https://codeload.github.com/fastapi/fastapi/zip/{revision}"
    if not archive.exists():
        temporary = archive.with_suffix(".partial")
        with urllib.request.urlopen(url, timeout=120) as response, temporary.open("wb") as stream:
            shutil.copyfileobj(response, stream)
        temporary.replace(archive)
    extracted = 0
    with zipfile.ZipFile(archive) as source:
        for item in source.infolist():
            relative = PurePosixPath(*PurePosixPath(item.filename).parts[1:])
            parts = relative.parts
            if not parts or ".." in parts or any(part in {".git", ".gitignore", ".gitattributes"} for part in parts):
                continue
            allowed = parts[:2] == ("docs", "en") or parts[0] == "docs_src" or str(relative) == "LICENSE" or (parts[0] == "fastapi" and relative.suffix == ".py")
            if item.is_dir() or not allowed:
                continue
            destination = settings.raw.joinpath(*parts)
            destination.parent.mkdir(parents=True, exist_ok=True)
            with source.open(item) as origin, destination.open("wb") as target:
                shutil.copyfileobj(origin, target)
            extracted += 1
    write_json(manifest_path, {"revision": revision, "downloaded_at": datetime.now(timezone.utc).isoformat(),
                              "archive_url": url, "archive_sha256": sha256_file(archive), "files": extracted})
    return settings.raw


def resolve_includes(content: str, source_file: Path, root: Path) -> tuple[str, dict[str, Any]]:
    report: dict[str, Any] = {"resolved": 0, "unresolved": [], "included_sources": [], "variants": []}

    def replace(match: re.Match[str]) -> str:
        expression = match.group(1).strip()
        path_match = re.match(r"(?:[\"']([^\"']+)[\"']|([^\s]+))(.*)", expression, re.DOTALL)
        if not path_match:
            report["unresolved"].append(expression)
            return "[Code include unavailable]"
        name = path_match.group(1) or path_match.group(2)
        arguments = path_match.group(3).strip()
        candidate = (source_file.parent / name).resolve()
        if not candidate.is_relative_to(root.resolve()) or not candidate.is_file():
            for directory in ("docs_src", "fastapi"):
                if f"{directory}/" in name:
                    candidate = (root / directory / name.split(f"{directory}/", 1)[1]).resolve()
                    break
        if not candidate.is_relative_to(root.resolve()) or not candidate.is_file():
            report["unresolved"].append(expression)
            return "[Code include unavailable]"
        unknown = re.sub(r"(?:hl|ln|lines|title)\[[^]]*\]", "", arguments).strip()
        if unknown:
            report["unresolved"].append(expression)
            return "[Code include arguments unsupported]"
        code = candidate.read_text(encoding="utf-8")
        ranges = re.search(r"(?:ln|lines)\[([^]]+)\]", arguments)
        if ranges:
            selected = []
            code_lines = code.splitlines()
            for specification in ranges.group(1).split(","):
                bounds = re.fullmatch(r"\s*(\d+)\s*(?:[:-]\s*(\d+)\s*)?", specification)
                if not bounds:
                    report["unresolved"].append(expression)
                    return "[Code include line range unsupported]"
                start = int(bounds.group(1))
                end = int(bounds.group(2) or start)
                selected.extend(code_lines[start - 1:end])
            code = "\n".join(selected)
        report["resolved"] += 1
        report["variants"].append(arguments)
        report["included_sources"].append(candidate.relative_to(root.resolve()).as_posix())
        language = {".py": "python", ".sh": "bash", ".json": "json", ".yaml": "yaml"}.get(candidate.suffix, "text")
        return f"\n```{language}\n{code.rstrip()}\n```\n"

    return INCLUDE.sub(replace, content), report


def normalize_markdown(content: str) -> str:
    parts = re.split(r"(```[^\n]*\n[\s\S]*?```|~~~[^\n]*\n[\s\S]*?~~~)", content)
    for index in range(0, len(parts), 2):
        prose = parts[index]
        prose = re.sub(r"<!--.*?-->", "", prose, flags=re.DOTALL)
        prose = re.sub(r"^\s*===\s+[\"'](.+?)[\"']\s*$", r"\1", prose, flags=re.MULTILINE)
        prose = re.sub(r"^\s*(?:!!!|\?\?\?)\s+\w+\s*(.*)$", r"\1", prose, flags=re.MULTILINE)
        prose = re.sub(r"^/{3,}(?:[ \t]*\w+(?:[ \t]*\|[ \t]*(.*))?)?[ \t]*$", lambda match: match.group(1) or "", prose, flags=re.MULTILINE)
        prose = re.sub(r"</?div\b[^>]*>", "", prose)
        prose = re.sub(r"^\s*:::\s*(.+)$", r"API reference: \1", prose, flags=re.MULTILINE)
        prose = re.sub(r"\{\.([\w-]+)(?:[^}]*)\}", "", prose)
        prose = re.sub(r"\{\{\s*[^}]+\s*\}\}", "", prose)
        parts[index] = prose
    return "".join(parts)


def ingest(settings: Settings) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    directory = settings.raw / "docs/en/docs"
    if not directory.is_dir():
        raise FileNotFoundError("Download the source first: python -m src.ingest --download")
    report: dict[str, Any] = {"pages": 0, "resolved": 0, "unresolved": [], "include_variants": []}
    chunks: list[dict[str, Any]] = []
    for path in sorted(directory.rglob("*.md")):
        relative = path.relative_to(directory)
        page = relative.with_suffix("").as_posix()
        page = page.removesuffix("index") if relative.stem == "index" else page + "/"
        content, includes = resolve_includes(path.read_text(encoding="utf-8"), path, settings.raw)
        content = normalize_markdown(content)
        parsed = sections(content)
        title = next((section["section"] for section in parsed if section["heading_path"]), relative.stem)
        document = {"page_title": title, "source_file": path.relative_to(settings.raw).as_posix(),
                    "source_url": DOMAIN + page, "content": content,
                    "included_sources": sorted(set(includes["included_sources"]))}
        chunks.extend(chunk_document(document, settings.chunk_size, settings.chunk_overlap))
        report["pages"] += 1
        report["resolved"] += includes["resolved"]
        report["unresolved"].extend({"file": str(relative), "include": item} for item in includes["unresolved"])
        report["include_variants"].extend(includes["variants"])
    report["include_variants"] = sorted(set(report["include_variants"]))
    report["chunks"] = len(chunks)
    write_jsonl(settings.processed / "chunks.jsonl", chunks)
    write_json(settings.processed / "ingestion_report.json", report)
    return chunks, report


def audit_source_coverage(settings: Settings) -> dict[str, Any]:
    from src.generator import python_example_issues, select_evidence_answers

    def code_keys(source_chunks: list[dict[str, Any]], *, eligible_only: bool = False) -> set[str]:
        keys = set()
        for chunk in source_chunks:
            contents = select_evidence_answers(chunk) if eligible_only else [chunk["content"]]
            for content in contents:
                for code in re.findall(r"```(?:python|Python)\s*\n(.*?)```", content, re.DOTALL):
                    try:
                        keys.add(ast.dump(ast.parse(code.strip()), include_attributes=False))
                    except SyntaxError:
                        continue
        return keys

    directory = settings.raw / "docs/en/docs"
    if not directory.is_dir():
        raise FileNotFoundError("Cached English documentation is required for an offline audit")
    chunks_path = settings.processed / "chunks.jsonl"
    chunks = [json.loads(line) for line in chunks_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    indexed: dict[str, list[dict[str, Any]]] = {}
    for chunk in chunks:
        indexed.setdefault(chunk["source_file"], []).append(chunk)
    pages = []
    referenced: set[str] = set()
    unresolved = []
    source_files: set[str] = set()
    regenerated_all: list[dict[str, Any]] = []
    for path in sorted(directory.rglob("*.md")):
        source_file = path.relative_to(settings.raw).as_posix()
        source_files.add(source_file)
        content, includes = resolve_includes(path.read_text(encoding="utf-8"), path, settings.raw)
        referenced.update(includes["included_sources"])
        unresolved.extend({"source_file": source_file, "include": item} for item in includes["unresolved"])
        normalized = normalize_markdown(content)
        active = indexed.get(source_file, [])
        relative = path.relative_to(directory)
        page = relative.with_suffix("").as_posix()
        page = page.removesuffix("index") if relative.stem == "index" else page + "/"
        parsed = sections(normalized)
        title = next((section["section"] for section in parsed if section["heading_path"]), relative.stem)
        regenerated = chunk_document({"source_file": source_file, "source_url": DOMAIN + page,
                          "page_title": title, "content": normalized}, settings.chunk_size, settings.chunk_overlap)
        regenerated_all.extend(regenerated)
        active_ids = {chunk["chunk_id"] for chunk in active}
        regenerated_ids = {chunk["chunk_id"] for chunk in regenerated}
        pages.append({"source_file": source_file, "active_chunks": len(active),
                      "regenerated_chunks": len(regenerated),
                      "missing_chunk_ids": sorted(regenerated_ids - active_ids),
                      "unexpected_chunk_ids": sorted(active_ids - regenerated_ids),
                      "included_sources": sorted(set(includes["included_sources"]))})
    companion_files = {path.relative_to(settings.raw).as_posix()
                       for path in (settings.raw / "docs_src").rglob("*.py")}
    active_code = code_keys(chunks)
    regenerated_code = code_keys(regenerated_all)
    active_eligible = code_keys(chunks, eligible_only=True)
    regenerated_eligible = code_keys(regenerated_all, eligible_only=True)
    companion_details = []
    novel_companion_code: set[str] = set()
    for source_file in sorted(companion_files - referenced):
        code = (settings.raw / source_file).read_text(encoding="utf-8")
        issues = python_example_issues(code)
        try:
            tree = ast.parse(code)
            identity = ast.dump(tree, include_attributes=False)
            if not tree.body:
                status = "empty_module"
            elif identity in regenerated_code:
                status = "code_already_in_documentation"
            elif issues:
                status = "static_checks_failed"
            elif identity in novel_companion_code:
                status = "duplicate_unreferenced_code"
            else:
                status = "needs_documentation_and_runtime_review"
                novel_companion_code.add(identity)
        except SyntaxError:
            status = "invalid_python"
        counterpart = source_file.replace("_py310", "_an_py310")
        companion_details.append({"source_file": source_file, "status": status, "static_issues": issues,
                                  "documented_annotated_counterpart": counterpart
                                  if counterpart != source_file and counterpart in referenced else None})
    companion_counts = {status: sum(item["status"] == status for item in companion_details)
                        for status in sorted({item["status"] for item in companion_details})}
    new_evidence = []
    seen_new_code = set()
    for chunk in regenerated_all:
        for answer in select_evidence_answers(chunk):
            identities = code_keys([{"content": answer}])
            if identities - active_eligible - seen_new_code:
                seen_new_code.update(identities)
                new_evidence.append({"source_file": chunk["source_file"], "section_url": chunk["section_url"],
                                     "chunk_id": chunk["chunk_id"], "answer": answer,
                                     "review_status": "unreviewed_not_training_data"})
    manifest_path = settings.raw / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    return {"source_revision": manifest.get("revision"), "chunks_sha256": sha256_file(chunks_path),
            "cached_pages": len(pages), "active_pages": len(indexed), "active_chunks": len(chunks),
            "missing_pages": [page["source_file"] for page in pages if not page["active_chunks"]],
            "unknown_active_pages": sorted(set(indexed) - source_files),
            "pages_with_chunk_drift": sum(bool(page["missing_chunk_ids"] or page["unexpected_chunk_ids"]) for page in pages),
            "unresolved_includes": unresolved, "companion_python_files": len(companion_files),
            "referenced_companion_python_files": len(companion_files & referenced),
            "unreferenced_companion_python_files": sorted(companion_files - referenced),
                 "companion_classification": companion_counts, "companion_details": companion_details,
                "novel_companions_with_documented_annotated_counterparts": sum(
                    item["status"] == "needs_documentation_and_runtime_review"
                    and item["documented_annotated_counterpart"] is not None for item in companion_details),
                "new_evidence_candidates": new_evidence,
                 "evidence_inventory": {"active_unique_parseable_code": len(active_code),
                            "regenerated_unique_parseable_code": len(regenerated_code),
                            "active_unique_eligible_code": len(active_eligible),
                            "regenerated_unique_eligible_code": len(regenerated_eligible),
                            "new_eligible_code": len(regenerated_eligible - active_eligible),
                            "lost_eligible_code": len(active_eligible - regenerated_eligible),
                            "novel_companion_code_needing_review": len(novel_companion_code)},
            "pages": pages,
            "limitations": ["Offline inventory covers the cached revision only, not current upstream coverage.",
                        "Evidence counts precede held-out exclusion, token limits, retrieval, existing-row deduplication and review.",
                        "AST identity removes formatting differences, not semantic duplicates such as Annotated alternatives.",
                            "Annotated counterparts are identified by documented file paths, not verified behavioral equivalence.",
                            "Unreferenced files may be duplicates, package markers or unsupported examples, not training rows.",
                            "Chunk drift is not automatically promoted; the active index and calibration are unchanged."]}


def validate_urls(urls: list[str], output: Path) -> list[dict[str, Any]]:
    import httpx
    from bs4 import BeautifulSoup

    results = []
    with httpx.Client(follow_redirects=True, timeout=30) as client:
        for url in dict.fromkeys(urls):
            try:
                response = client.get(url.split("#", 1)[0])
                parsed = urlparse(str(response.url))
                anchor = urlparse(url).fragment
                soup = BeautifulSoup(response.text, "html.parser")
                valid = response.status_code == 200 and parsed.hostname == "fastapi.tiangolo.com" and (not anchor or soup.find(id=anchor) is not None)
                results.append({"url": url, "final_url": str(response.url), "valid": bool(valid), "status": response.status_code})
            except httpx.HTTPError as error:
                results.append({"url": url, "valid": False, "error": type(error).__name__})
    write_json(output, results)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--revision")
    parser.add_argument("--validate-urls", type=int, default=10)
    parser.add_argument("--audit-coverage", action="store_true")
    parser.add_argument("--audit-output", type=Path)
    arguments = parser.parse_args()
    if arguments.audit_output and not arguments.audit_coverage:
        parser.error("--audit-output requires --audit-coverage")
    if arguments.audit_coverage and (arguments.download or arguments.revision):
        parser.error("Coverage auditing is offline; download/revision options cannot be combined")
    settings = load_settings()
    if arguments.audit_coverage:
        report = audit_source_coverage(settings)
        if arguments.audit_output:
            with arguments.audit_output.open("x", encoding="utf-8") as stream:
                json.dump(report, stream, indent=2)
                stream.write("\n")
        print(json.dumps({key: value for key, value in report.items()
                          if key not in {"pages", "unreferenced_companion_python_files", "companion_details", "new_evidence_candidates"}}, indent=2))
        return
    if arguments.download:
        download_source(settings, arguments.revision)
    chunks, report = ingest(settings)
    print(json.dumps({key: value for key, value in report.items() if key != "include_variants"}, indent=2))
    if arguments.validate_urls:
        stride = max(1, len(chunks) // arguments.validate_urls)
        results = validate_urls([chunk["section_url"] for chunk in chunks[::stride]][:arguments.validate_urls], settings.processed / "url_validation.json")
        print(f"URL validation: {sum(item['valid'] for item in results)}/{len(results)} passed")


if __name__ == "__main__":
    main()