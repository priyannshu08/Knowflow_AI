"""User-run Hub HTTP API uploads. Preview by default; never invoked automatically."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from src.config import ROOT, load_settings

PATTERNS = {
    "model": ["*.gguf", "manifest.json", "README.md"],
    "dataset": ["fastapi_qa.jsonl", "train.jsonl", "validation.jsonl", "dataset_report.json"],
    "space": ["README.md", "requirements.txt", "requirements-core.txt", "requirements-gguf.txt", "app.py", "src/*.py", "app/*.py", "data/processed/chunks.jsonl", "data/processed/calibration_thresholds.json"],
}
DENIED_PARTS = {".git", ".gitignore", ".gitattributes", ".env", ".venv", "raw", "feedback.db"}


def allowed_files(folder: Path, kind: str) -> list[Path]:
    selected = sorted({path for pattern in PATTERNS[kind] for path in folder.glob(pattern) if path.is_file()})
    for path in selected:
        relative = path.relative_to(folder)
        if path.is_symlink() or any(part in DENIED_PARTS for part in relative.parts):
            raise ValueError(f"Unsafe upload candidate: {relative}")
        if not path.resolve().is_relative_to(folder.resolve()):
            raise ValueError("Upload path escapes selected directory")
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=list(PATTERNS))
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--execute", action="store_true", help="Explicitly authorize this upload")
    args = parser.parse_args()
    load_settings()
    folder = args.folder.resolve()
    files = allowed_files(folder, args.kind)
    if not files:
        raise SystemExit("No allowlisted files found")
    print("Allowlisted files:")
    for path in files:
        print(path.relative_to(folder).as_posix())
    if not args.execute:
        print("PREVIEW ONLY. No Hub write performed.")
        return
    token = os.getenv("HF_TOKEN")
    if not token:
        raise SystemExit("Set HF_TOKEN privately in your environment; never put it in a command argument")
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    kind = args.kind
    options = {"space_sdk": "gradio"} if kind == "space" else {}
    api.create_repo(args.repo_id, repo_type=kind, exist_ok=True, **options)
    api.upload_folder(repo_id=args.repo_id, repo_type=kind, folder_path=folder,
                      allow_patterns=[path.relative_to(folder).as_posix() for path in files],
                      ignore_patterns=["**/.env*", "**/.venv/**", "**/data/raw/**", "**/feedback.db", "**/.git/**"])


if __name__ == "__main__":
    main()