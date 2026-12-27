"""Resumable four-configuration evaluation; two views from each generation."""

from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import re
import sys
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.api_client import FreeAPIClient
from src.config import ROOT, load_settings
from src.evidence import EvidenceGate
from src.generator import (REFUSAL, SYSTEM_PROMPT, LocalGenerator, build_messages, citation_urls,
                           is_refusal, source_urls, validate_response)
from src.models import BASE_FILENAME
from src.rag_pipeline import context_chunks
from src.retriever import HybridRetriever
from src.utils import digest, sha256_file, tokens, write_json, write_jsonl

CONFIGURATIONS = {"base": "Base LLM", "base_rag": "Base + RAG", "finetuned_rag": "Fine-tuned + RAG", "api_rag": "Free API + RAG"}


def lexical_support(text: str, chunks: list[dict[str, Any]]) -> float | None:
    if is_refusal(text) or not chunks:
        return None
    body = text.split("**Source**", 1)[0]
    claims = [set(tokens(sentence)) for sentence in re.split(r"[.!?\n]+", body) if len(tokens(sentence)) >= 4]
    evidence = set(tokens(" ".join(chunk["content"] for chunk in chunks)))
    return sum(len(claim & evidence) / len(claim) for claim in claims) / len(claims) if claims else 0.0


def metrics(rows: list[dict[str, Any]], view: str, rag: bool) -> dict[str, Any]:
    usable = [row for row in rows if row.get("status") == "ok"]
    answerable = [row for row in usable if row["question"]["answerable"]]
    negatives = [row for row in usable if not row["question"]["answerable"]]
    attempted = [row for row in answerable if not is_refusal(row[view])]
    cited = sum(source_urls(row[view]) == [row["question"]["expected_section_url"]] for row in attempted)
    legacy = sum(citation_urls(row[view]) == [row["question"]["expected_section_url"]] for row in attempted)
    supports = [lexical_support(row[view], row["context"]) for row in attempted] if rag else []
    supports = [score for score in supports if score is not None]
    return {"completed": len(usable), "errors": len(rows) - len(usable),
            "retrieval_hit_at_5": sum(row["hit"] for row in answerable) / len(answerable) if rag and answerable else None,
            "citation_correctness": cited / len(attempted) if attempted else None,
            "legacy_all_url_correctness": legacy / len(attempted) if attempted else None,
            "answer_coverage": len(attempted) / len(answerable) if answerable else None,
            "groundedness": None,
            "lexical_support_proxy": sum(supports) / len(supports) if supports else None,
            "correct_refusal_rate": sum(is_refusal(row[view]) for row in negatives) / len(negatives) if negatives else None,
            "denominators": {"answerable": len(answerable), "generated_answerable_responses": len(attempted), "unanswerable": len(negatives)}}


def model_for(name: str) -> tuple[Any, str]:
    if name == "api_rag":
        model = FreeAPIClient()
        return model, digest([model.provider, model.model])
    path = ROOT / "models/base" / BASE_FILENAME
    if name == "finetuned_rag":
        value = os.getenv("FINETUNED_MODEL_PATH", "")
        if not value:
            raise FileNotFoundError("FINETUNED_MODEL_PATH is unset; no fine-tuned model exists yet")
        path = Path(value)
    if not path.is_file():
        raise FileNotFoundError(f"Model file unavailable: {path.name}")
    return LocalGenerator(path, finetuned=name == "finetuned_rag", allow_fallback=False), sha256_file(path)


def run(limit: int | None, max_tokens: int, names: list[str], *, answer_mode: str = "generation") -> dict[str, Any]:
    if answer_mode not in {"generation", "extractive"}:
        raise ValueError("Unknown answer mode")
    if answer_mode == "extractive" and names != ["base_rag"]:
        raise ValueError("Extractive evaluation requires only the base_rag configuration")
    settings = load_settings()
    questions = json.loads((ROOT / "eval/eval_questions.json").read_text(encoding="utf-8"))
    if limit is not None:
        questions = questions[:limit]
    retriever = HybridRetriever(settings)
    gate = EvidenceGate(settings)
    retrievals = {}
    for question in questions:
        cache = ROOT / "eval/cache/retrieval" / (digest([question, retriever.fingerprint, settings.use_reranker, settings.top_k]) + ".json")
        if cache.exists():
            retrieved = json.loads(cache.read_text(encoding="utf-8"))
        else:
            retrieved = retriever.retrieve_top_k(question["question"], 5)
            write_json(cache, retrieved)
        retrievals[question["id"]] = retrieved
    report: dict[str, Any] = {"question_count": len(questions), "max_tokens": max_tokens if answer_mode == "generation" else None,
                              "answer_mode": answer_mode, "configs": {}, "views": {"model_only": {}, "full_system": {}}}
    review_rows = []
    for name in CONFIGURATIONS:
        if name not in names:
            report["configs"][name] = {"status": "not_run"}
            continue
        try:
            model, identity = model_for(name)
        except (ValueError, OSError) as error:
            report["configs"][name] = {"status": "unavailable", "reason": str(error)}
            continue
        rag = name != "base"
        cache_name = name if answer_mode == "generation" else f"{name}_extractive"
        rows = []
        try:
            for question in questions:
                retrieved = retrievals[question["id"]] if rag else []
                context = context_chunks(retrieved)
                messages = build_messages(question["question"], context, rag=rag)
                key = digest([identity, messages, max_tokens, "eval-v1", SYSTEM_PROMPT])
                if answer_mode == "extractive":
                    key = digest([identity, messages, "extractive-eval-v1", sha256_file(Path(__file__).resolve().parents[1] / "src/generator.py")])
                cache = ROOT / "eval/cache" / cache_name / (key + ".json")
                try:
                    if cache.exists():
                        generation = json.loads(cache.read_text(encoding="utf-8"))
                    else:
                        if answer_mode == "extractive":
                            raw = model.select_grounded_answer(question["question"], context)
                        else:
                            raw = model.generate(messages, max_tokens)
                        generation = {"raw": raw, "model_identity": identity}
                        write_json(cache, generation)
                    decision = gate.check(question["question"], context)
                    valid, reason = validate_response(generation["raw"], context) if rag else (True, "no_rag_baseline")
                    final = REFUSAL if rag and (not decision.sufficient or not valid) else generation["raw"]
                    row = {"status": "ok", "question": question, "model_only": generation["raw"], "full_system": final,
                           "gate": decision.to_dict() if rag else None, "context": context, "retrieved": retrieved,
                           "validation_passed": valid, "validation_reason": reason,
                           "hit": any(chunk["source_url"] == question["expected_source_page"] for chunk in retrieved)}
                    rows.append(row)
                    if question["answerable"]:
                        review_rows.append({"configuration": name, "id": question["id"], "question": question["question"],
                                            "output": generation["raw"], "context": context,
                                            "full_system_output": final, "human_groundedness": None,
                                            "human_groundedness_full_system": None, "human_citation_relevance": None,
                                            "reviewer": "", "notes": ""})
                except Exception as error:
                    logging.exception("Configuration %s question %s failed", name, question["id"])
                    rows.append({"status": "error", "question": question, "error": type(error).__name__})
                write_json(ROOT / "eval/cache" / f"{cache_name}_intermediate.json", rows)
                print(f"{cache_name}: {len(rows)}/{len(questions)} questions processed", flush=True)
        finally:
            model.close()
            del model
            gc.collect()
        report["configs"][name] = {"status": "completed" if all(row["status"] == "ok" for row in rows) else "partial", "identity": identity}
        for view in report["views"]:
            report["views"][view][name] = metrics(rows, view, rag)
    suffix = "_smoke" if limit is not None and limit < 50 else ""
    if answer_mode == "extractive":
        suffix += "_extractive"
    write_json(ROOT / f"eval/metrics{suffix}.json", report)
    review_path = ROOT / f"eval/human_review{suffix}.jsonl"
    if not review_path.exists():
        write_jsonl(review_path, sorted(review_rows, key=lambda row: digest([row["configuration"], row["id"]]))[:20])
    render_report(report, ROOT / f"eval/results{suffix}.md")
    return report


def render_report(report: dict[str, Any], path: Path) -> None:
    lines = ["# KnowFlow AI Evaluation", "", f"Questions: {report['question_count']}; max_tokens: {report['max_tokens']}. Partial smoke runs are not benchmark results.", "",
             "RAG generation runs with the evidence gate OFF. Model-only uses raw generations. Full-system reuses those generations and applies the recorded gate and deterministic response validator; no regeneration.", "",
             "Groundedness requires human review (0 unsupported, 0.5 partially supported, 1 fully supported including code and relevance). Lexical support is only a word-overlap proxy, not factual correctness. No-retrieval groundedness is N/A. Refusals are excluded from citation/groundedness denominators; coverage is reported to prevent inflated precision.", ""]
    fields = [("Retrieval Hit@5", "retrieval_hit_at_5"), ("Citation Correctness", "citation_correctness"), ("Groundedness (human)", "groundedness"),
              ("Correct Refusal Rate", "correct_refusal_rate"), ("Answer Coverage", "answer_coverage"), ("Lexical Support Proxy", "lexical_support_proxy")]
    if report.get("answer_mode") == "extractive":
        lines[2] = f"Questions: {report['question_count']}; mode: local documentation excerpt selection. Partial smoke runs are not benchmark results."
        lines[4] = "The app's excerpt selector runs with the evidence gate OFF. Model-only contains its selection/refusal output, not free-form generation. Full-system applies the recorded gate and response validator to the same selection; no second model call. Selection uses the model's context budget, not the generation max_tokens option."
    if any("legacy_all_url_correctness" in scores for view in report["views"].values() for scores in view.values()):
        fields.insert(2, ("Legacy All-URL Match", "legacy_all_url_correctness"))
        lines += ["Citation correctness requires the exact expected URL in the Source field. "
                  "Legacy all-URL match also counts example and prose URLs.", ""]
    for view, configurations in report["views"].items():
        lines += [f"## {view.replace('_', ' ').title()}", "", "| Metric | " + " | ".join(CONFIGURATIONS.values()) + " |", "|---|---|---|---|---|"]
        for label, field in fields:
            values = []
            for name in CONFIGURATIONS:
                status = report["configs"][name]["status"]
                if status in {"unavailable", "not_run"}:
                    values.append(status.replace("_", " "))
                elif name == "base" and field in {"retrieval_hit_at_5", "groundedness", "lexical_support_proxy"}:
                    values.append("N/A")
                else:
                    value = configurations.get(name, {}).get(field)
                    values.append(("TBD (human review)" if field == "groundedness" else "N/A (no denominator)") if value is None else f"{100 * value:.1f}%")
            lines.append("| " + label + " | " + " | ".join(values) + " |")
        lines.append("")
    lines += ["## Availability", ""] + [f"- {CONFIGURATIONS[name]}: {entry['status']}. {entry.get('reason', '')}" for name, entry in report["configs"].items()]
    for view, configurations in report["views"].items():
        for name, statistics in configurations.items():
            if "human_review_count" in statistics:
                lines.append(f"- Human groundedness review count ({view}, {name}): {statistics['human_review_count']}; reviewed subset only.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max_tokens", type=int, default=256)
    parser.add_argument("--configs", nargs="+", choices=list(CONFIGURATIONS), default=list(CONFIGURATIONS))
    parser.add_argument("--answer-mode", choices=["generation", "extractive"], default="generation")
    args = parser.parse_args()
    if args.limit is not None and not 1 <= args.limit <= 50:
        parser.error("--limit must be between 1 and 50")
    if not 1 <= args.max_tokens <= 1024:
        parser.error("--max_tokens must be between 1 and 1024")
    if args.answer_mode == "extractive" and args.configs != ["base_rag"]:
        parser.error("--answer-mode extractive requires --configs base_rag")
    logging.basicConfig(filename=ROOT / "eval/eval_error.log", level=logging.ERROR)
    report = run(args.limit, args.max_tokens, args.configs, answer_mode=args.answer_mode)
    print(json.dumps(report["configs"], indent=2))


if __name__ == "__main__":
    main()