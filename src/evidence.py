"""Fail-closed evidence decisions; rank-fusion scores are never confidence."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any

from src.config import Settings
from src.utils import tokens


@dataclass(frozen=True)
class EvidenceDecision:
    sufficient: bool
    reason: str
    dense_similarity: float | None
    reranker_score: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class EvidenceGate:
    def __init__(self, settings: Settings, lexical_minimum: float = 0.0) -> None:
        self.dense_threshold = settings.dense_threshold
        self.reranker_threshold = settings.reranker_threshold
        self.use_reranker = settings.use_reranker
        self.lexical_minimum = lexical_minimum
        path = settings.processed / "calibration_thresholds.json"
        if path.exists():
            calibrated = json.loads(path.read_text(encoding="utf-8"))
            if self.dense_threshold is None:
                self.dense_threshold = calibrated["dense_threshold"]
            if self.reranker_threshold is None:
                self.reranker_threshold = calibrated.get("reranker_threshold")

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