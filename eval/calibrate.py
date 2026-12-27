"""Build a local heading-derived calibration set and fit independent thresholds."""

from __future__ import annotations

import argparse
import json
import random
from typing import Any

from src.config import load_settings
from src.rag_pipeline import context_chunks
from src.retriever import HybridRetriever
from src.utils import digest, read_jsonl, write_json, write_jsonl

UNRELATED = [
    ("What is the exact mass of the planet Neptune in kilograms?", "neptune"),
    ("What were the closing prices of the Nikkei index on 2022-03-03?", "nikkei"),
    ("What is the full amino acid sequence of human titin?", "titin"),
    ("How many seats did the Whig party win in the 1832 British election?", "whig"),
    ("What is the melting temperature of hafnium carbide?", "hafnium"),
    ("How should a Yamaha MT-07 valve clearance be adjusted?", "mt-07"),
    ("What are the opening hours of the Louvre on 2030-01-01?", "louvre"),
    ("What is the proof of Fermat's Last Theorem?", "fermat"),
    ("How do I perform a backhand topspin in table tennis?", "topspin"),
    ("What is the recipe for a traditional bouillabaisse?", "bouillabaisse"),
    ("What is the orbital period of the exoplanet Kepler-186f?", "kepler-186f"),
    ("What is the official Scrabble score of the word quizzify?", "quizzify"),
    ("What was the 1927 wheat harvest in Saskatchewan?", "saskatchewan"),
    ("How does the Krebs cycle produce succinyl-CoA?", "succinyl"),
    ("What are the dimensions of the Rosetta Stone?", "rosetta stone"),
    ("How do I service the escapement of a mechanical wristwatch?", "escapement"),
    ("What is the historical etymology of the Sanskrit word ahimsa?", "ahimsa"),
    ("What was the score in the 1987 Rugby World Cup final?", "1987 rugby"),
    ("What is the seismic velocity of the Mohorovicic discontinuity?", "mohorovicic"),
    ("How do I interpret a Beethoven symphony's original manuscript?", "beethoven"),
]
FICTIONAL_OPTIONS = ["auto_shard_requests", "quantum_route_cache", "grpc_auto_transpile", "sql_rollback_policy",
                     "redis_consensus_mode", "jwt_auto_rotate_days", "built_in_payment_processor", "kafka_exactly_once",
                     "automatic_pci_certification", "graphql_schema_automerge", "route_gpu_affinity", "tenant_blockchain_id",
                     "auto_fix_deadlocks", "http_teleport_mode", "postgres_wal_repair", "cors_ai_predictor",
                     "dependency_time_travel", "response_telepathy", "asgi_quantum_scheduler", "auto_synthesize_tests"]


def build_set() -> list[dict[str, Any]]:
    settings = load_settings()
    chunks = read_jsonl(settings.processed / "chunks.jsonl")
    candidates = [chunk for chunk in chunks if "/tutorial/" in chunk["source_url"] and "```python" in chunk["content"]
                  and len(chunk["content"]) > 300 and len(chunk["section"]) > 8]
    candidates.sort(key=lambda chunk: digest(chunk["chunk_id"]))
    seen = set()
    rows = []
    for chunk in candidates:
        if chunk["section_url"] in seen:
            continue
        seen.add(chunk["section_url"])
        rows.append({"question": f"In the {chunk['page_title']} guide, what does the section '{chunk['section']}' demonstrate?",
                     "answerable": True, "category": "answerable", "source_url": chunk["section_url"],
                     "label_basis": "Question explicitly asks about this ingested heading and its attached example.",
                     "review_excerpt": chunk["content"][:1000]})
        if len(rows) == 40:
            break
    corpus = "\n".join(chunk["content"] for chunk in chunks).lower()
    for question, keyword in UNRELATED:
        if keyword in corpus:
            raise ValueError(f"Negative keyword appears in corpus; review label: {keyword}")
        rows.append({"question": question, "answerable": False, "category": "unanswerable",
                     "source_url": None, "label_basis": f"Outside FastAPI scope; full-corpus keyword absent: {keyword}"})
    for option in FICTIONAL_OPTIONS:
        if option in corpus:
            raise ValueError(f"Fictional option unexpectedly found: {option}")
        rows.append({"question": f"How do I set FastAPI's built-in {option} option on the FastAPI application?",
                     "answerable": False, "category": "hard_negative", "source_url": None,
                     "label_basis": f"Fictional API option; no occurrence in complete documentation: {option}"})
    if len(rows) != 80:
        raise ValueError("Could not construct the required 80-row calibration set")
    for index, row in enumerate(rows, 1):
        row["id"] = f"cal-{index:03d}"
    write_jsonl(settings.processed / "calibration.jsonl", rows)
    return rows


def error_counts(rows: list[dict[str, Any]], field: str, threshold: float) -> dict[str, int]:
    return {"false_accepts": sum(not row["answerable"] and row[field] >= threshold for row in rows),
            "false_refusals": sum(row["answerable"] and row[field] < threshold for row in rows),
            "answerable": sum(row["answerable"] for row in rows),
            "unanswerable": sum(not row["answerable"] for row in rows)}


def select_threshold(rows: list[dict[str, Any]], field: str) -> float:
    candidates = sorted({row[field] for row in rows} | {max(row[field] for row in rows) + 1e-6})

    def objective(threshold: float) -> tuple[float, float]:
        errors = error_counts(rows, field, threshold)
        cost = 2 * errors["false_accepts"] / max(1, errors["unanswerable"]) + errors["false_refusals"] / max(1, errors["answerable"])
        return cost, -threshold

    return min(candidates, key=objective)


def calibrate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    settings = load_settings()
    retriever = HybridRetriever(settings)
    measured = []
    for row in rows:
        path = settings.cache / "calibration" / (digest([row["question"], retriever.fingerprint, settings.use_reranker]) + ".json")
        if path.exists():
            retrieved = json.loads(path.read_text(encoding="utf-8"))
        else:
            retrieved = retriever.retrieve_top_k(row["question"])
            write_json(path, retrieved)
        supplied = context_chunks(retrieved)
        measured.append({**row, "dense": max((item["dense_similarity"] for item in supplied), default=-1.0),
                 "reranker": max((item["reranker_score"] for item in supplied if item["reranker_score"] is not None), default=None),
                 "supplied_urls": [item["section_url"] for item in supplied],
                         "retrieved_urls": [item["section_url"] for item in retrieved]})
    fit, validation = [], []
    randomizer = random.Random(42)
    for category in ("answerable", "unanswerable", "hard_negative"):
        group = [row for row in measured if row["category"] == category]
        randomizer.shuffle(group)
        boundary = len(group) * 3 // 4
        fit.extend(group[:boundary])
        validation.extend(group[boundary:])
    threshold = select_threshold(fit, "dense")
    reranker = select_threshold(fit, "reranker") if all(row["reranker"] is not None for row in fit) else None
    report = {"dense_threshold": threshold, "reranker_threshold": reranker,
              "score_scope": "generation-context-v1",
              "method": "Fixed-seed stratified 60/20 split; minimize 2*false-accept-rate + false-refusal-rate on fit only; scores calibrated independently.",
              "composition": {"answerable": 40, "unanswerable": 20, "hard_negative": 20},
              "corpus_fingerprint": retriever.fingerprint, "calibration_hash": digest(rows),
              "fit_dense": error_counts(fit, "dense", threshold),
              "validation_dense": error_counts(validation, "dense", threshold),
              "validation_reranker": error_counts(validation, "reranker", reranker) if reranker is not None else None,
              "fit_ids": [row["id"] for row in fit], "validation_ids": [row["id"] for row in validation],
              "limitations": "Small heading-derived set; keyword absence is not semantic proof. Review excerpts and negatives. Thresholds do not guarantee factual correctness."}
    write_json(settings.processed / "calibration_thresholds.json", report)
    write_jsonl(settings.processed / "calibration_audit.jsonl", measured)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true")
    args = parser.parse_args()
    rows = build_set() if args.build else read_jsonl(load_settings().processed / "calibration.jsonl")
    if not rows:
        raise SystemExit("Run python -m eval.calibrate --build")
    print(json.dumps(calibrate(rows), indent=2))


if __name__ == "__main__":
    main()