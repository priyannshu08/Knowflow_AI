"""Composable retrieval, gate-off generation, and post-generation validation."""

from __future__ import annotations

from typing import Any

from src.config import Settings, load_settings
from src.evidence import EvidenceGate
from src.generator import REFUSAL, LocalGenerator, build_messages, validate_response
from src.retriever import HybridRetriever


def context_chunks(chunks: list[dict[str, Any]], character_budget: int = 6500) -> list[dict[str, Any]]:
    selected, used = [], 0
    for chunk in chunks:
        cost = len(chunk["content"]) + len(chunk["section_url"]) + len(chunk["page_title"]) + len(chunk["section"]) + 80
        if used + cost <= character_budget:
            selected.append(chunk)
            used += cost
    return selected


class RAGPipeline:
    def __init__(self, retriever: Any = None, generator: Any = None, settings: Settings | None = None,
                 *, answer_mode: str = "generation") -> None:
        if answer_mode not in {"generation", "extractive"}:
            raise ValueError("Unknown answer mode")
        self.answer_mode = answer_mode
        self.settings = settings or load_settings()
        self.retriever = retriever or HybridRetriever(self.settings)
        self.generator = generator or LocalGenerator(finetuned=True)
        self.gate = EvidenceGate(self.settings)

    def answer(self, question: str, gate_enabled: bool = True, max_tokens: int | None = None,
               retrieved: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        if not question.strip() or len(question) > 2000:
            raise ValueError("Question must contain 1 to 2000 characters")
        chunks = retrieved if retrieved is not None else self.retriever.retrieve_top_k(question, self.settings.top_k)
        supplied = context_chunks(chunks)
        decision = self.gate.check(question, supplied)
        if gate_enabled and not decision.sufficient:
            raw = REFUSAL
        elif self.answer_mode == "extractive":
            raw = self.generator.select_grounded_answer(question, supplied)
        else:
            raw = self.generator.generate(build_messages(question, supplied), max_tokens or self.settings.max_tokens)
        valid, reason = validate_response(raw, supplied)
        final = raw if valid else REFUSAL
        return {"question": question, "answer": final, "raw_answer": raw,
                "gate": decision.to_dict(), "gate_enabled": gate_enabled,
                "validation_passed": valid, "validation_reason": reason,
                "retrieved_sources": chunks, "context_sources": supplied,
                "active_model": self.generator.active_model, "answer_mode": self.answer_mode}