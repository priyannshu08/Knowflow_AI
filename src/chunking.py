"""Heading-first Markdown chunking with stable content-addressed IDs."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from src.utils import digest

HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
EXPLICIT_ID = re.compile(r"\s*\{\s*#([^\s}]+)[^}]*\}\s*$")


def slugify(heading: str) -> str:
    text = re.sub(r"<[^>]+>", "", heading)
    text = re.sub(r"\[([^]]+)\]\([^)]*\)", r"\1", text)
    text = text.replace("`", "").replace("*", "")
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    text = re.sub(r"[^\w\s-]", "", text).strip().lower()
    return re.sub(r"[-\s]+", "-", text)


def sections(content: str) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    hierarchy: list[tuple[int, str]] = []
    seen: set[str] = set()
    lines: list[str] = []
    current: dict[str, Any] = {"section": "Overview", "anchor": "", "heading_path": []}
    fence: str | None = None

    def flush() -> None:
        text = "\n".join(lines).strip()
        if text:
            result.append({**current, "content": text})

    for line in content.splitlines():
        marker = re.match(r"^\s*(`{3,}|~{3,})", line)
        if marker:
            run = marker.group(1)
            if fence is None:
                fence = run
            elif run[0] == fence[0] and len(run) >= len(fence):
                fence = None
            lines.append(line)
            continue
        match = HEADING.match(line) if fence is None else None
        if not match:
            lines.append(line)
            continue
        flush()
        level, title = len(match.group(1)), match.group(2)
        explicit = EXPLICIT_ID.search(title)
        title = EXPLICIT_ID.sub("", title).strip()
        anchor = explicit.group(1) if explicit else slugify(title)
        if not explicit:
            base, suffix = anchor, 1
            while anchor in seen:
                anchor = f"{base}_{suffix}"
                suffix += 1
        seen.add(anchor)
        while hierarchy and hierarchy[-1][0] >= level:
            hierarchy.pop()
        hierarchy.append((level, title))
        current = {"section": title, "anchor": anchor, "heading_path": [item[1] for item in hierarchy]}
        lines = [f"{'#' * level} {title}"]
    flush()
    return result


def split_content(content: str, size: int, overlap: int) -> list[str]:
    """Keep fenced blocks intact when they fit; re-fence oversized blocks."""
    blocks = re.findall(r"```[^\n]*\n[\s\S]*?```|~~~[^\n]*\n[\s\S]*?~~~|[^\n]+(?:\n(?!\n|```|~~~)[^\n]+)*", content)
    pieces: list[str] = []
    for block in blocks:
        if len(block) <= size:
            pieces.append(block)
            continue
        code = re.match(r"^(```|~~~)([^\n]*)\n([\s\S]*?)\1$", block)
        opening = f"{code.group(1)}{code.group(2)}\n" if code else ""
        closing = "\n" + code.group(1) if code else ""
        body = code.group(3) if code else block
        capacity = size - len(opening) - len(closing)
        while body:
            end = min(len(body), capacity)
            if end < len(body):
                boundary = body.rfind("\n", 0, end)
                if boundary > capacity // 2:
                    end = boundary
            pieces.append(opening + body[:end].strip() + closing)
            body = body[end:].lstrip("\n")
    output: list[str] = []
    current = ""
    for piece in pieces:
        if current and len(current) + len(piece) + 2 > size:
            output.append(current)
            tail = current[-overlap:] if overlap and "```" not in current and "~~~" not in current else ""
            current = tail if len(tail) + len(piece) + 2 <= size else ""
        current = (current + "\n\n" + piece).strip()
    if current:
        output.append(current)
    return output


def chunk_evidence_document(document: dict[str, Any], target_bytes: int = 1200) -> list[dict[str, Any]]:
    """Experimental soft byte target; keep paragraphs and fenced examples whole."""
    if target_bytes < 128:
        raise ValueError("Evidence chunk target must be >=128 bytes")
    output = []
    for section in sections(document["content"]):
        blocks: list[tuple[str, bool]] = []
        lines: list[str] = []
        fence: str | None = None
        for line in section["content"].splitlines(keepends=True):
            marker = re.match(r"^\s*(`{3,}|~{3,})", line)
            if fence is not None:
                lines.append(line)
                if re.fullmatch(r"\s*" + re.escape(fence[0]) + "{" + str(len(fence)) + r",}\s*", line):
                    blocks.append(("".join(lines).strip(), True))
                    lines, fence = [], None
            elif marker:
                if lines:
                    blocks.append(("".join(lines).strip(), False))
                lines, fence = [line], marker.group(1)
            elif not line.strip():
                if lines:
                    blocks.append(("".join(lines).strip(), False))
                    lines = []
            else:
                lines.append(line)
        if lines:
            blocks.append(("".join(lines).strip(), fence is not None))
        units: list[tuple[str, bool]] = []
        for text, is_code in blocks:
            if is_code and units and not units[-1][1]:
                text = units.pop()[0] + "\n\n" + text
            units.append((text, is_code))
        parts: list[str] = []
        current = ""
        for text, _ in units:
            combined = (current + "\n\n" + text).strip()
            if current and len(combined.encode("utf-8")) > target_bytes:
                parts.append(current)
                current = text
            else:
                current = combined
        if current:
            parts.append(current)
        url = document["source_url"] + ("#" + section["anchor"] if section["anchor"] else "")
        metadata = {key: value for key, value in document.items() if key != "content"}
        for part in parts:
            output.append({**metadata, "section": section["section"], "section_url": url,
                           "heading_path": section["heading_path"], "content": part,
                           "chunk_id": digest([document["source_file"], url, part])})
    return output


def chunk_document(document: dict[str, Any], size: int = 6000, overlap: int = 400) -> list[dict[str, Any]]:
    if size < 128 or not 0 <= overlap < size:
        raise ValueError("Chunk size must be >=128 and overlap must be smaller")
    output = []
    for section in sections(document["content"]):
        url = document["source_url"] + ("#" + section["anchor"] if section["anchor"] else "")
        for part in split_content(section["content"], size, overlap):
            metadata = {key: value for key, value in document.items() if key != "content"}
            output.append({**metadata, "section": section["section"], "section_url": url,
                           "heading_path": section["heading_path"], "content": part,
                           "chunk_id": digest([document["source_file"], url, part])})
    return output