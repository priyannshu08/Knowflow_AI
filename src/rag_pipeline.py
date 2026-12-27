"""Composable retrieval, gate-off generation, and post-generation validation."""

from __future__ import annotations

from typing import Any

from src.config import Settings, load_settings
from src.evidence import RECOVERY_DENSE_FLOOR, EvidenceDecision, EvidenceGate
from src.generator import (REFUSAL, LocalGenerator, build_messages, focused_excerpt, paragraph_candidates, is_refusal,
                           section_candidate, validate_excerpt, validate_explanation, validate_response)
from src.retriever import HybridRetriever, rank_sections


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

    def _focused_answer(self, question: str, chunks: list[dict[str, Any]]) -> tuple[str, dict[str, Any], EvidenceDecision] | None:
        options = []
        for chunk in chunks:
            if chunk["dense_similarity"] < RECOVERY_DENSE_FLOOR:
                continue
            candidate = focused_excerpt(question, chunk)
            if candidate:
                score, answer = candidate
                prose = answer.removeprefix("**Answer**").split("**Code Example**")[0].split("**Source**")[0].strip()
                text = f"{chunk['page_title']} > {chunk['section']}\n{prose}"
                options.append((score + 4 * chunk["dense_similarity"], text, answer, chunk))
        if not options:
            return None
        similarities = self.retriever.paragraph_scores(question, [item[1] for item in options])
        for (_, _, answer, chunk), similarity in sorted(zip(options, similarities, strict=True),
                                                       key=lambda pair: pair[0][0], reverse=True):
            decision = self.gate.check_paragraph(question, chunk, answer, similarity)
            if decision.sufficient:
                return answer, chunk, decision
        return None

    def _search_sections(self, question: str, seeds: list[dict[str, Any]], siblings: list[dict[str, Any]],
                         supplied: list[dict[str, Any]], rejected: str | None) -> tuple[str, dict[str, Any], EvidenceDecision] | None:
        used = {chunk["chunk_id"] for chunk in supplied}
        candidates = []
        for chunk in seeds + siblings:
            decision = self.gate.check(question, [chunk])
            if not decision.sufficient and not self.gate.recovery_sources(question, [chunk]):
                continue
            candidate = section_candidate(question, chunk, snippets_only=chunk["chunk_id"] in used)
            if not candidate or candidate == rejected or len(candidate) > 6500:
                continue
            if not decision.sufficient:
                if not self.gate.recovery_supported(question, candidate):
                    continue
                decision = EvidenceDecision(True, "Section passed dense and MiniLM recovery checks",
                                            chunk["dense_similarity"], chunk["passage_score"])
            candidates.append((candidate, chunk, decision))
        if candidates:
            best = max(candidates, key=lambda item: item[1]["passage_score"])
            if self.generator.verify_excerpt(question, best[0]):
                return best
            # Do not retry rejected code with a different introductory paragraph.
            if "**Code Example**" in best[0]:
                return None
        excluded = {answer for answer, _, _ in candidates}
        if rejected:
            excluded.add(rejected)
        return self._search_paragraphs(question, seeds + siblings, excluded)

    def _search_paragraphs(self, question: str, chunks: list[dict[str, Any]],
                           excluded: set[str]) -> tuple[str, dict[str, Any], EvidenceDecision] | None:
        if not self.gate.allow_paragraph_recovery or self.gate.dense_threshold is None:
            return None
        options = [(text, answer, chunk) for chunk in chunks if chunk["dense_similarity"] >= RECOVERY_DENSE_FLOOR
                   for text, answer in paragraph_candidates(question, chunk)
                   if answer not in excluded and len(answer) <= 6500]
        if not options:
            return None
        scores = self.retriever.paragraph_scores(question, [text for text, _, _ in options])
        ranked = sorted(zip(scores, options, strict=True), key=lambda pair: pair[0], reverse=True)
        for score, (_, answer, chunk) in ranked:
            decision = self.gate.check_paragraph(question, chunk, answer, score)
            if not decision.sufficient:
                continue
            if self.generator.verify_paragraph(question, answer):
                return answer, chunk, decision
            break
        return None

    def answer(self, question: str, gate_enabled: bool = True, max_tokens: int | None = None,
               retrieved: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        if not question.strip() or len(question) > 2000:
            raise ValueError("Question must contain 1 to 2000 characters")
        if retrieved is not None:
            chunks = retrieved
        elif self.answer_mode == "extractive" and self.settings.use_passage_ranking:
            chunks = self.retriever.retrieve_passages(question, self.settings.top_k)
        elif self.answer_mode == "extractive" and self.settings.use_section_ranking and not self.settings.use_reranker:
            pool = self.retriever.retrieve_top_k(question, max(8, self.settings.top_k))
            chunks = rank_sections(question, pool)[:self.settings.top_k]
        else:
            chunks = self.retriever.retrieve_top_k(question, self.settings.top_k)
        supplied = context_chunks(chunks)
        hierarchical = (self.settings.use_hierarchical_retrieval and self.answer_mode == "extractive"
                        and gate_enabled and retrieved is None and bool(chunks))
        siblings = self.retriever.retrieve_siblings(question, chunks) if hierarchical else []
        rejected = None
        rejected_code = False
        if hierarchical and self.gate.allow_paragraph_recovery and self.gate.dense_threshold is not None:
            focused = self._focused_answer(question, chunks + siblings)
            if focused and self.generator.verify_paragraph(question, focused[0]):
                answer, source, decision = focused
                return {"question": question, "answer": answer, "raw_answer": answer,
                        "gate": decision.to_dict(), "gate_enabled": gate_enabled,
                        "validation_passed": True, "validation_reason": "focused_excerpt",
                        "retrieved_sources": chunks if source in chunks else [*chunks, source],
                        "context_sources": [source], "active_model": self.generator.active_model,
                        "answer_mode": self.answer_mode}
            if focused:
                rejected = focused[0]
                if "**Code Example**" in rejected:
                    # A different introduction must not resurrect a rejected example.
                    code = rejected.split("```python\n", 1)[1].split("\n```", 1)[0]
                    supplied = [chunk for chunk in supplied if code not in chunk["content"]]
                    rejected_code = True
        decision = self.gate.check(question, supplied)
        recovery = []
        if gate_enabled and not decision.sufficient and self.answer_mode == "extractive":
            recovery = self.gate.recovery_sources(question, supplied)
            if recovery:
                supplied = recovery
                decision = EvidenceDecision(True, "Dense and MiniLM recovery checks passed",
                                            recovery[0]["dense_similarity"], recovery[0]["passage_score"])
        if gate_enabled and not decision.sufficient:
            raw = REFUSAL
        elif self.answer_mode == "extractive":
            raw = self.generator.select_grounded_answer(question, supplied)
        else:
            raw = self.generator.generate(build_messages(question, supplied), max_tokens or self.settings.max_tokens)
        if (self.answer_mode == "extractive" and self.settings.use_grounded_fallback
                and gate_enabled and decision.sufficient and raw == REFUSAL):
            sources = recovery or [chunk for chunk in supplied if self.gate.check(question, [chunk]).sufficient]
            raw = self.generator.grounded_explanation(question, sources, max_tokens or self.settings.max_tokens)
            if raw == REFUSAL:
                valid, reason = validate_response(raw, supplied)
            else:
                valid, reason = validate_explanation(question, raw, sources)
        elif self.answer_mode == "extractive" and self.settings.use_passage_ranking:
            valid, reason = validate_excerpt(question, raw, supplied)
        else:
            valid, reason = validate_response(raw, supplied)
        if recovery and valid and not is_refusal(raw) and not self.gate.recovery_supported(question, raw):
            valid, reason = False, "insufficient_recovery_prose"
        if raw == rejected:
            valid, reason = False, "rejected_excerpt"
        final = raw if valid else REFUSAL
        if hierarchical and final == REFUSAL and not rejected_code:
            alternate = self._search_sections(question, chunks, siblings, supplied, rejected)
            if alternate:
                raw, source, decision = alternate
                supplied = [source]
                if source not in chunks:
                    chunks = [*chunks, source]
                final, valid, reason = raw, True, "verified_section_excerpt"
        return {"question": question, "answer": final, "raw_answer": raw,
                "gate": decision.to_dict(), "gate_enabled": gate_enabled,
                "validation_passed": valid, "validation_reason": reason,
                "retrieved_sources": chunks, "context_sources": supplied,
                "active_model": self.generator.active_model, "answer_mode": self.answer_mode}