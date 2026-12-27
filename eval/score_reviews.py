"""Aggregate explicit human labels; never replace human review with an LLM score."""

from __future__ import annotations

import argparse
import json

from eval.run_eval import render_report
from src.config import ROOT
from src.generator import is_refusal
from src.utils import read_jsonl, write_json


def reviewed_score(review: dict, row: dict, view: str) -> float | None:
    if (row["model_only"] != review["output"] or row["context"] != review["context"]
            or row["full_system"] != review.get("full_system_output")):
        raise ValueError("Human review is stale; archive it and create a fresh review sheet")
    if is_refusal(row[view]):
        return None
    score = review.get("human_groundedness" if view == "model_only" else "human_groundedness_full_system")
    if score is None:
        return None
    if isinstance(score, bool) or score not in (0, 0.5, 1) or not review.get("reviewer", "").strip() or not review.get("notes", "").strip():
        raise ValueError("Each label requires reviewer, notes, and score 0, 0.5, or 1")
    return float(score)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    suffix = "_smoke" if args.smoke else ""
    metrics_path = ROOT / f"eval/metrics{suffix}.json"
    report = json.loads(metrics_path.read_text(encoding="utf-8"))
    reviews = read_jsonl(ROOT / f"eval/human_review{suffix}.jsonl")
    identifiers = [(review["configuration"], review["id"]) for review in reviews]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("Duplicate human review rows would bias the aggregate")
    accepted = 0
    for view in ("model_only", "full_system"):
        for name, statistics in report["views"][view].items():
            if name == "base":
                continue
            current = json.loads((ROOT / f"eval/cache/{name}_intermediate.json").read_text(encoding="utf-8"))
            outputs = {row["question"]["id"]: row for row in current if row["status"] == "ok"}
            scores = []
            for review in reviews:
                if review["configuration"] != name:
                    continue
                row = outputs.get(review["id"])
                if row is None:
                    raise ValueError("Human review does not match the cached generation; create a fresh review sheet")
                score = reviewed_score(review, row, view)
                if score is None:
                    continue
                scores.append(score)
            statistics["groundedness"] = sum(scores) / len(scores) if scores else None
            statistics["human_review_count"] = len(scores)
            accepted += len(scores)
    if not accepted:
        raise SystemExit("No completed human reviews; metrics remain TBD")
    report["human_review_warning"] = "Groundedness is the mean over the reviewed subset only; report review counts and selection bias."
    write_json(metrics_path, report)
    render_report(report, ROOT / f"eval/results{suffix}.md")
    print(f"Aggregated {accepted} explicit human labels; no generations executed")


if __name__ == "__main__":
    main()