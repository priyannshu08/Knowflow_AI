"""Fail-closed evidence decisions; rank-fusion scores are never confidence."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any

from src.config import Settings
from src.retriever import relevance_terms
from src.utils import tokens

RECOVERY_DENSE_FLOOR = 0.67


@dataclass(frozen=True)
class EvidenceDecision:
    sufficient: bool
    reason: str
    dense_similarity: float | None
    reranker_score: float | None
    paragraph_similarity: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class EvidenceGate:
    def __init__(self, settings: Settings, lexical_minimum: float = 0.0) -> None:
        self.dense_threshold = settings.dense_threshold
        self.reranker_threshold = settings.reranker_threshold
        self.use_reranker = settings.use_reranker
        self.allow_passage_recovery = settings.use_passage_ranking and settings.dense_threshold is None
        self.allow_paragraph_recovery = (self.allow_passage_recovery and settings.use_hierarchical_retrieval
                                         and settings.embedding_model == "BAAI/bge-small-en-v1.5")
        self.lexical_minimum = lexical_minimum
        path = settings.processed / "calibration_thresholds.json"
        if path.exists():
            calibrated = json.loads(path.read_text(encoding="utf-8"))
            if self.dense_threshold is None:
                self.dense_threshold = calibrated["dense_threshold"]
            if self.reranker_threshold is None:
                self.reranker_threshold = calibrated.get("reranker_threshold")

    def recovery_sources(self, question: str, chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Secondary MiniLM guard, fitted on the 60 calibration fit IDs, not the benchmark."""
        if not self.allow_passage_recovery or self.dense_threshold is None:
            return []
        identifiers = {word for word in tokens(question) if "_" in word}
        return [chunk for chunk in chunks
                if chunk["dense_similarity"] >= RECOVERY_DENSE_FLOOR and chunk.get("passage_score", float("-inf")) >= 3.0
                and identifiers <= set(tokens(chunk["content"]))]

    def check_paragraph(self, question: str, chunk: dict[str, Any], answer: str, score: float) -> EvidenceDecision:
        decision = self.check(question, [chunk])
        if decision.sufficient or not self.allow_paragraph_recovery or self.dense_threshold is None:
            return decision
        if self.recovery_sources(question, [chunk]) and self.recovery_supported(question, answer):
            reason = "Paragraph passed joint recovery checks"
        # BGE cosine on page title, heading and paragraph; fit on 60 calibration IDs, rounded up.
        elif chunk["dense_similarity"] >= RECOVERY_DENSE_FLOOR and 0.771 <= score <= 1.000001:
            reason = "Paragraph passed calibrated BGE check"
        else:
            return decision
        return EvidenceDecision(True, reason, chunk["dense_similarity"], chunk["passage_score"], score)

    @staticmethod
    def recovery_supported(question: str, answer: str) -> bool:
        # An incidental identifier in code or the citation cannot supply the explanation.
        prose = answer.removeprefix("**Answer**").split("**Code Example**")[0].split("**Source**")[0]
        terms = relevance_terms(question)
        # Count a compound API name only when the question explicitly asks about that exact name.
        identifiers = {word for word in tokens(question) if "_" in word}
        prose_tokens = set(tokens(prose))
        if not identifiers <= prose_tokens:
            return False
        words = relevance_terms(" ".join(word for word in prose_tokens if "_" not in word or word in identifiers))
        matches = len(terms & words)
        return matches >= 2 and 2 * matches > len(terms)

    def check(self, question: str, chunks: list[dict[str, Any]]) -> EvidenceDecision:
        if not chunks:
            return EvidenceDecision(False, "No retrieved context", None, None)
        maximum = max(float(chunk["dense_similarity"]) for chunk in chunks)
        if self.dense_threshold is None:
            return EvidenceDecision(False, "Evidence thresholds have not been calibrated", maximum, None)
        if self.use_reranker and self.reranker_threshold is None:
            return EvidenceDecision(False, "Reranker threshold has not been calibrated", maximum, None)
        query_words = set(tokens(question))
        for chunk in chunks:
            dense = float(chunk["dense_similarity"])
            rerank = chunk.get("reranker_score")
            overlap = len(query_words & set(tokens(chunk["content"]))) / max(1, len(query_words))
            if dense < self.dense_threshold or overlap < self.lexical_minimum:
                continue
            if self.use_reranker and (rerank is None or rerank < self.reranker_threshold):
                continue
            return EvidenceDecision(True, "A chunk passes all configured evidence checks", dense, rerank)
        return EvidenceDecision(False, "No chunk passes all configured evidence checks", maximum, None)