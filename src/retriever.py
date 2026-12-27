"""Persistent BGE cosine retrieval plus BM25 and reciprocal rank fusion."""

from __future__ import annotations

import argparse
import json
import logging
from functools import lru_cache
from typing import Any

from src.chunking import split_content
from src.config import Settings, load_settings
from src.utils import digest, read_jsonl, tokens

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

_COMMON = set("a an the i how what where when why which can could would should do does is are show give "
              "explain please use using in with to of and or for on by as it my from be that this fastapi".split())


def relevance_terms(text: str) -> set[str]:
    words = tokens(text.replace("_", " "))
    return {word[:-1] if len(word) > 4 and word.endswith("s") and not word.endswith("ss") else word
            for word in words if word not in _COMMON}


def rank_sections(query: str, chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Break close hybrid retrieval scores using headings and explicit API identifiers."""
    terms = relevance_terms(query)
    identifiers = {word for word in tokens(query) if "_" in word}

    def score(chunk: dict[str, Any]) -> float:
        headings = relevance_terms(chunk["page_title"] + " " + chunk["section"])
        overlap = len(terms & headings) / max(1, len(terms))
        exact = bool(identifiers and identifiers <= set(tokens(chunk["content"])))
        return chunk["rrf_score"] * (1 + 0.25 * overlap + 0.25 * exact)

    return sorted(chunks, key=score, reverse=True)


def reciprocal_rank_fusion(rankings: list[list[str]], constant: int = 60) -> dict[str, float]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, identifier in enumerate(dict.fromkeys(ranking), start=1):
            scores[identifier] = scores.get(identifier, 0.0) + 1.0 / (constant + rank)
    return scores


class PassageRanker:
    """Search short passages, returning only intact parents for evidence and citation."""

    def __init__(self, chunks: list[dict[str, Any]], settings: Settings) -> None:
        from rank_bm25 import BM25Okapi
        from sentence_transformers import CrossEncoder

        path = settings.cache / "ms-marco-MiniLM-L-2-v2"
        if not (path / "model.safetensors").is_file():
            raise FileNotFoundError(f"Missing local passage reranker: {path}")
        self.model = CrossEncoder(str(path), device="cpu", max_length=256)
        self.passages = []
        self.ids = []
        self.headings = {}
        for chunk in chunks:
            key = chunk["chunk_id"]
            heading = " > ".join(dict.fromkeys([chunk["page_title"], *chunk["heading_path"], chunk["section"]]))
            self.headings[key] = heading
            for passage in split_content(chunk["content"], 700, 80):
                self.ids.append(key)
                self.passages.append(passage)
        self.heading_index = BM25Okapi([tokens(text) for text in self.headings.values()])
        self.passage_index = BM25Okapi([tokens(text) for text in self.passages])
        self._scores = lru_cache(maxsize=1)(self._score_passages)

    def _score_passages(self, question: str) -> tuple[dict[str, float], dict[str, float], dict[str, str]]:
        words = tokens(question)
        scores = self.passage_index.get_scores(words)
        best = {}
        for index, key in enumerate(self.ids):
            if key not in best or scores[index] > scores[best[key]]:
                best[key] = index
        headings = dict(zip(self.headings, self.heading_index.get_scores(words)))
        passages = {key: scores[index] for key, index in best.items()}
        return headings, passages, {key: self.headings[key] + "\n" + self.passages[index] for key, index in best.items()}

    def search(self, question: str) -> tuple[list[list[str]], dict[str, str]]:
        headings, passages, texts = self._scores(question)
        rankings = [sorted((key for key in source if source[key] > 0), key=source.__getitem__, reverse=True)[:16]
                    for source in (headings, passages)]
        return rankings, texts

    def sibling_sections(self, question: str, pages: dict[str, list[dict[str, Any]]],
                         seeds: list[dict[str, Any]]) -> list[dict[str, Any]]:
        headings, passages, texts = self._scores(question)
        seen = {chunk["chunk_id"] for chunk in seeds}
        candidates = []
        for url in dict.fromkeys(chunk["source_url"] for chunk in seeds):
            siblings = {c["chunk_id"]: c for c in pages[url] if c["chunk_id"] not in seen}
            rankings = [sorted((key for key in siblings if scores[key] > 0),
                               key=scores.__getitem__, reverse=True) for scores in (headings, passages)]
            fused = reciprocal_rank_fusion(rankings)
            # Bound each page independently so a long changelog cannot monopolize the reranker.
            for key in sorted(fused, key=fused.__getitem__, reverse=True)[:5]:
                candidates.append({**siblings[key], "rrf_score": fused[key], "reranker_score": None})
        if candidates:
            self.rerank(question, candidates, texts)
        return candidates

    def rerank(self, question: str, chunks: list[dict[str, Any]], passages: dict[str, str]) -> None:
        pairs = [(question, passages[chunk["chunk_id"]]) for chunk in chunks]
        scores = self.model.predict(pairs, batch_size=8, show_progress_bar=False)
        for chunk, score in zip(chunks, scores, strict=True):
            chunk["passage_score"] = float(score)
        chunks.sort(key=lambda chunk: chunk["passage_score"], reverse=True)


class HybridRetriever:
    def __init__(self, settings: Settings | None = None) -> None:
        import chromadb
        from chromadb.config import Settings as ChromaSettings
        from rank_bm25 import BM25Okapi

        self.settings = settings or load_settings()
        self.chunks = read_jsonl(self.settings.processed / "chunks.jsonl")
        if not self.chunks:
            raise FileNotFoundError("Run python -m src.ingest --download first")
        self.by_id = {chunk["chunk_id"]: chunk for chunk in self.chunks}
        self.pages: dict[str, list[dict[str, Any]]] = {}
        for chunk in self.chunks:
            self.pages.setdefault(chunk["source_url"], []).append(chunk)
        self._query_vector = lru_cache(maxsize=1)(self._encode_query)
        self.fingerprint = digest([self.settings.embedding_model, sorted(self.by_id)])
        self.bm25 = BM25Okapi([tokens(chunk["content"]) for chunk in self.chunks])
        self.client = chromadb.PersistentClient(path=str(self.settings.root / "data/chroma_db"),
                                               settings=ChromaSettings(anonymized_telemetry=False))
        self.collection = self.client.get_or_create_collection(
            "fastapi_bge_" + digest(self.settings.embedding_model)[:12],
            metadata={"hnsw:space": "cosine", "embedding_model": self.settings.embedding_model},
            embedding_function=None,
        )
        if self.collection.metadata.get("hnsw:space") != "cosine":
            raise ValueError("The existing collection is not configured for cosine distance")
        self._encoder: Any = None
        self._reranker: Any = None
        self._passage_ranker: PassageRanker | None = None
        self.reranker_error: str | None = None

    @property
    def encoder(self) -> Any:
        if self._encoder is None:
            from sentence_transformers import SentenceTransformer
            import torch

            torch.set_num_threads(2)
            self._encoder = SentenceTransformer(self.settings.embedding_model, device="cpu",
                                                cache_folder=str(self.settings.cache / "embeddings"))
        return self._encoder

    def build(self) -> dict[str, int]:
        existing = set(self.collection.get(include=[])["ids"])
        obsolete = sorted(existing - self.by_id.keys())
        for start in range(0, len(obsolete), 500):
            self.collection.delete(ids=obsolete[start:start + 500])
        pending = [chunk for chunk in self.chunks if chunk["chunk_id"] not in existing]
        batch_size = self.settings.embedding_batch_size
        for start in range(0, len(pending), batch_size):
            batch = pending[start:start + batch_size]
            embeddings = self.encoder.encode([chunk["content"] for chunk in batch],
                                              batch_size=batch_size, normalize_embeddings=True)
            self.collection.upsert(ids=[chunk["chunk_id"] for chunk in batch], embeddings=embeddings.tolist(),
                                   documents=[chunk["content"] for chunk in batch],
                                   metadatas=[{"source_url": chunk["source_url"], "section_url": chunk["section_url"],
                                               "metadata_json": json.dumps(chunk)} for chunk in batch])
            if start % 200 == 0:
                print(f"Embedded {min(start + batch_size, len(pending))}/{len(pending)} new chunks", flush=True)
        return {"embedded": len(pending), "unchanged": len(existing & self.by_id.keys()), "removed": len(obsolete)}

    def retrieve_top_k(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        return self.retrieve_candidates(query, top_k)[:top_k]

    def retrieve_candidates(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        return self._retrieve(query, top_k, None)

    def retrieve_passages(self, query: str, top_k: int) -> list[dict[str, Any]]:
        if self._passage_ranker is None:
            self._passage_ranker = PassageRanker(self.chunks, self.settings)
        return self._retrieve(query, top_k, self._passage_ranker)[:top_k]

    def _encode_query(self, query: str) -> Any:
        return self.encoder.encode([QUERY_PREFIX + query], normalize_embeddings=True)[0]

    def paragraph_scores(self, query: str, texts: list[str]) -> list[float]:
        vectors = self.encoder.encode(texts, batch_size=self.settings.embedding_batch_size,
                                      normalize_embeddings=True, show_progress_bar=False)
        return (vectors @ self._query_vector(query)).tolist()

    def retrieve_siblings(self, query: str, seeds: list[dict[str, Any]]) -> list[dict[str, Any]]:
        import numpy as np

        if self._passage_ranker is None:
            self._passage_ranker = PassageRanker(self.chunks, self.settings)
        candidates = self._passage_ranker.sibling_sections(query, self.pages, seeds)
        if not candidates:
            return []
        vector = self._query_vector(query)
        stored = self.collection.get(ids=[c["chunk_id"] for c in candidates], include=["embeddings"])
        embeddings = dict(zip(stored["ids"], stored["embeddings"], strict=True))
        for chunk in candidates:
            embedding = embeddings[chunk["chunk_id"]]
            chunk["dense_similarity"] = float(np.dot(embedding, vector) / max(np.linalg.norm(embedding), 1e-12))
        return candidates

    def _retrieve(self, query: str, top_k: int, ranker: PassageRanker | None) -> list[dict[str, Any]]:
        import numpy as np

        if not query.strip() or top_k < 1:
            raise ValueError("Provide a nonempty question and positive top_k")
        if set(self.collection.get(include=[])["ids"]) != self.by_id.keys():
            raise RuntimeError("Index is missing or stale. Run python -m src.retriever --build")
        limit = min(len(self.chunks), max(top_k * 4, 20))
        query_embedding = self._query_vector(query) if ranker is not None else self._encode_query(query)
        dense = self.collection.query(query_embeddings=[query_embedding.tolist()], n_results=limit, include=["distances"])
        dense_ids = dense["ids"][0]
        dense_scores = {identifier: 1.0 - float(distance)
                        for identifier, distance in zip(dense_ids, dense["distances"][0])}
        sparse_scores = self.bm25.get_scores(tokens(query))
        sparse_indices = sorted(range(len(self.chunks)), key=lambda index: (-sparse_scores[index], index))[:limit]
        sparse_ids = [self.chunks[index]["chunk_id"] for index in sparse_indices if sparse_scores[index] > 0]
        sparse_ranks = {identifier: rank for rank, identifier in enumerate(sparse_ids, 1)}
        sparse_lookup = {chunk["chunk_id"]: float(score) for chunk, score in zip(self.chunks, sparse_scores)}
        rankings = [dense_ids, sparse_ids]
        passages = {}
        if ranker is not None:
            extra, passages = ranker.search(query)
            rankings.extend(extra)
        fused = reciprocal_rank_fusion(rankings)
        missing = [identifier for identifier in fused if identifier not in dense_scores]
        if missing:
            stored = self.collection.get(ids=missing, include=["embeddings"])
            for identifier, embedding in zip(stored["ids"], stored["embeddings"]):
                dense_scores[identifier] = float(np.dot(embedding, query_embedding) / max(np.linalg.norm(embedding), 1e-12))
        results = [{**self.by_id[identifier], "dense_similarity": dense_scores[identifier],
                    "bm25_score": sparse_lookup.get(identifier, 0.0), "bm25_rank": sparse_ranks.get(identifier),
                    "rrf_score": score, "reranker_score": None}
                   for identifier, score in sorted(fused.items(), key=lambda item: (-item[1], item[0]))]
        if ranker is not None:
            results = results[:max(top_k, 20)]
            ranker.rerank(query, results, passages)
        elif self.settings.use_reranker:
            try:
                if self._reranker is None:
                    from sentence_transformers import CrossEncoder
                    self._reranker = CrossEncoder("BAAI/bge-reranker-base", device="cpu", max_length=512)
                scores = self._reranker.predict([(query, item["content"]) for item in results], batch_size=2)
                for item, score in zip(results, scores):
                    item["reranker_score"] = float(score)
                results.sort(key=lambda item: item["reranker_score"], reverse=True)
            except (OSError, RuntimeError, ImportError) as error:
                self.reranker_error = str(error)
                logging.warning("Reranker unavailable; returning RRF ranking: %s", type(error).__name__)
        return results


def retrieve_top_k(query: str, top_k: int = 5) -> list[dict[str, Any]]:
    return HybridRetriever().retrieve_top_k(query, top_k)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--query")
    arguments = parser.parse_args()
    retriever = HybridRetriever()
    if arguments.build:
        print(retriever.build())
    if arguments.query:
        print(json.dumps(retriever.retrieve_top_k(arguments.query), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()