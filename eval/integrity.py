"""Benchmark source/leakage checks and complete-corpus negative search audit."""

from __future__ import annotations

import argparse
import json

from src.config import ROOT
from src.ingest import validate_urls
from src.retriever import QUERY_PREFIX, HybridRetriever
from src.utils import read_jsonl, tokens, write_json
from training.generate_dataset import near_duplicate


def verify(check_http: bool = False, audit_negatives: bool = False) -> dict:
    questions = json.loads((ROOT / "eval/eval_questions.json").read_text(encoding="utf-8"))
    chunks = read_jsonl(ROOT / "data/processed/chunks.jsonl")
    sections = {(chunk["source_url"], chunk["section"], chunk["section_url"]) for chunk in chunks}
    assert len(questions) == 50 and sum(row["answerable"] for row in questions) == 42
    assert len({row["id"] for row in questions}) == 50
    reserved = read_jsonl(ROOT / "data/processed/fastapi_qa.jsonl") + read_jsonl(ROOT / "data/processed/calibration.jsonl")
    for row in questions:
        if row["answerable"]:
            assert (row["expected_source_page"], row["expected_section"], row["expected_section_url"]) in sections, row
        else:
            assert all(row[field] is None for field in ("expected_source_page", "expected_section", "expected_section_url"))
            assert row["unsupported_reason"]
        assert not any(near_duplicate(row["question"], other["question"]) for other in reserved), row["question"]
    report = {"questions": 50, "answerable": 42, "unanswerable": 8, "source_metadata": "passed", "leakage": "passed"}
    if check_http:
        validations = validate_urls([row["expected_section_url"] for row in questions if row["answerable"]], ROOT / "eval/url_validation.json")
        report["http_passed"] = sum(row["valid"] for row in validations)
        report["http_checked"] = len(validations)
    if audit_negatives:
        import numpy as np

        retriever = HybridRetriever()
        stored = retriever.collection.get(include=["embeddings"])
        matrix = np.asarray(stored["embeddings"])
        matrix /= np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)
        audits = []
        for row in questions:
            if row["answerable"]:
                continue
            embedding = retriever.encoder.encode([QUERY_PREFIX + row["question"]], normalize_embeddings=True)[0]
            similarities = matrix @ embedding
            dense_indices = np.argsort(similarities)[::-1][:10]
            sparse = retriever.bm25.get_scores(tokens(row["question"]))
            sparse_indices = np.argsort(sparse)[::-1][:10]
            keyword_hits = [chunk["section_url"] for chunk in chunks if row["audit_keyword"] in chunk["content"].lower()]
            audits.append({"id": row["id"], "question": row["question"], "reason": row["unsupported_reason"],
                           "keyword_hits": keyword_hits, "searched_chunks": len(chunks),
                           "dense": [{"url": retriever.by_id[stored["ids"][int(index)]]["section_url"], "similarity": float(similarities[index]),
                                      "excerpt": retriever.by_id[stored["ids"][int(index)]]["content"][:600]} for index in dense_indices],
                           "bm25": [{"url": chunks[int(index)]["section_url"], "score": float(sparse[index]), "excerpt": chunks[int(index)]["content"][:600]} for index in sparse_indices],
                           "review_status": "requires-document-inspection; scores alone cannot establish unanswerability"})
        write_json(ROOT / "eval/negative_audit.json", audits)
        report["negative_audit"] = "Complete-corpus dense/BM25/keyword searches saved; inspect candidates manually"
    write_json(ROOT / "eval/integrity_report.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--http", action="store_true")
    parser.add_argument("--audit-negatives", action="store_true")
    arguments = parser.parse_args()
    print(json.dumps(verify(arguments.http, arguments.audit_negatives), indent=2))