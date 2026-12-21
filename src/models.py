"""Verified Hub downloads only; this module never uploads or invokes Git."""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

from src.config import ROOT, load_settings
from src.utils import sha256_file, write_json

BASE_REPO = "Qwen/Qwen2.5-1.5B-Instruct-GGUF"
BASE_FILENAME = "qwen2.5-1.5b-instruct-q4_k_m.gguf"
BASE_REVISION = "91cad51170dc346986eccefdc2dd33a9da36ead9"


def download_model(finetuned: bool = False) -> Path:
    from huggingface_hub import HfApi, hf_hub_download

    prefix = "HF_MODEL" if finetuned else "BASE_MODEL"
    repository = os.getenv(f"{prefix}_REPO_ID") or ("" if finetuned else BASE_REPO)
    filename = os.getenv(f"{prefix}_FILENAME") or ("" if finetuned else BASE_FILENAME)
    revision = os.getenv(f"{prefix}_REVISION") or ("" if finetuned else BASE_REVISION)
    if not repository or not filename or not revision:
        raise ValueError(f"Set {prefix}_REPO_ID, {prefix}_FILENAME, and {prefix}_REVISION")
    if Path(filename).name != filename or not filename.endswith(".gguf"):
        raise ValueError("Model filename must be a plain .gguf filename")
    token = os.getenv("HF_TOKEN") or False
    information = HfApi(token=token).model_info(repository, revision=revision, files_metadata=True)
    entry = next((item for item in information.siblings or [] if item.rfilename == filename), None)
    if entry is None:
        raise FileNotFoundError(f"Model file not found: {repository}/{filename}")
    destination = ROOT / "models" / ("finetuned" if finetuned else "base")
    path = destination / filename
    expected = os.getenv("HF_MODEL_SHA256") if finetuned else None
    if not expected and entry.lfs:
        expected = entry.lfs.sha256
    if not path.exists() or not expected or sha256_file(path) != expected:
        cached = Path(hf_hub_download(repository, filename, revision=information.sha,
                                     token=token, cache_dir=ROOT / "data/cache/huggingface"))
        destination.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(cached, path)
    actual = sha256_file(path)
    if expected and actual != expected:
        raise ValueError(f"Checksum mismatch for {path.name}; do not load this file")
    write_json(destination / "manifest.json", {
        "repository": repository, "filename": filename, "revision": information.sha,
        "sha256": actual, "publisher_checksum_verified": bool(expected),
    })
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--finetuned", action="store_true")
    arguments = parser.parse_args()
    load_settings()
    print(download_model(arguments.finetuned))


if __name__ == "__main__":
    main()