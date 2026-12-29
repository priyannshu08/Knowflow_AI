"""Prepare an allowlisted local Space bundle; no upload, Git, or model copies."""

from __future__ import annotations

import shutil

from src.config import ROOT


def prepare() -> None:
    destination = ROOT / "dist/space"
    files = [*ROOT.glob("src/*.py"), *ROOT.glob("app/*.py"),
             ROOT / "data/processed/chunks.jsonl", ROOT / "data/processed/calibration_thresholds.json",
             ROOT / "requirements-gguf.txt"]
    for path in files:
        if not path.is_file() or path.is_symlink():
            raise FileNotFoundError(f"Required regular file is missing: {path.name}")
        target = destination / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    for origin, target in [("deployment/README.md", "README.md"), ("deployment/requirements.txt", "requirements.txt"),
                           ("deployment/app.py", "app.py"), ("requirements.txt", "requirements-core.txt")]:
        shutil.copyfile(ROOT / origin, destination / target)
    print(destination)


if __name__ == "__main__":
    prepare()