"""Persistent BGE cosine retrieval plus BM25 and reciprocal rank fusion."""

from __future__ import annotations

import argparse
import json
import logging
from typing import Any

from src.config import Settings, load_settings
from src.utils import digest, read_jsonl, tokens

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def reciprocal_rank_fusion(rankings: list[list[str]], constant: int = 60) -> dict[str, float]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, identifier in enumerate(dict.fromkeys(ranking), start=1):
            scores[identifier] = scores.get(identifier, 0.0) + 1.0 / (constant + rank)
    return scores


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
        import numpy as np

        if not query.strip() or top_k < 1:
            raise ValueError("Provide a nonempty question and positive top_k")
        if set(self.collection.get(include=[])["ids"]) != self.by_id.keys():
            raise RuntimeError("Index is missing or stale. Run python -m src.retriever --build")
        limit = min(len(self.chunks), max(top_k * 4, 20))
        query_embedding = self.encoder.encode([QUERY_PREFIX + query], normalize_embeddings=True)[0]
        dense = self.collection.query(query_embeddings=[query_embedding.tolist()], n_results=limit, include=["distances"])
        dense_ids = dense["ids"][0]
        dense_scores = {identifier: 1.0 - float(distance)
                        for identifier, distance in zip(dense_ids, dense["distances"][0])}
        sparse_scores = self.bm25.get_scores(tokens(query))
        sparse_indices = sorted(range(len(self.chunks)), key=lambda index: (-sparse_scores[index], index))[:limit]
        sparse_ids = [self.chunks[index]["chunk_id"] for index in sparse_indices if sparse_scores[index] > 0]
        sparse_ranks = {identifier: rank for rank, identifier in enumerate(sparse_ids, 1)}
        sparse_lookup = {chunk["chunk_id"]: float(score) for chunk, score in zip(self.chunks, sparse_scores)}
        fused = reciprocal_rank_fusion([dense_ids, sparse_ids])
        missing = [identifier for identifier in fused if identifier not in dense_scores]
        if missing:
            stored = self.collection.get(ids=missing, include=["embeddings"])
            for identifier, embedding in zip(stored["ids"], stored["embeddings"]):
                dense_scores[identifier] = float(np.dot(embedding, query_embedding) / max(np.linalg.norm(embedding), 1e-12))
        results = [{**self.by_id[identifier], "dense_similarity": dense_scores[identifier],
                    "bm25_score": sparse_lookup.get(identifier, 0.0), "bm25_rank": sparse_ranks.get(identifier),
                    "rrf_score": score, "reranker_score": None}
                   for identifier, score in sorted(fused.items(), key=lambda item: (-item[1], item[0]))]
        if self.settings.use_reranker:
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