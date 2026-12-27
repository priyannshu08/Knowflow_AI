"""Central configuration; importing this module never loads model weights."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def optional_float(name: str) -> float | None:
    value = os.getenv(name, "").strip()
    return float(value) if value else None


@dataclass(frozen=True)
class Settings:
    root: Path = ROOT
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_batch_size: int = 8
    chunk_size: int = 6000
    chunk_overlap: int = 400
    top_k: int = field(default_factory=lambda: int(os.getenv("TOP_K", "5")))
    max_tokens: int = field(default_factory=lambda: int(os.getenv("MAX_TOKENS", "256")))
    use_reranker: bool = field(default_factory=lambda: os.getenv("USE_RERANKER", "false").lower() == "true")
    dense_threshold: float | None = field(default_factory=lambda: optional_float("DENSE_THRESHOLD"))
    reranker_threshold: float | None = field(default_factory=lambda: optional_float("RERANKER_THRESHOLD"))
    use_section_ranking: bool = field(default_factory=lambda: os.getenv("USE_SECTION_RANKING", "false").lower() == "true")
    use_passage_ranking: bool = field(default_factory=lambda: os.getenv("USE_PASSAGE_RANKING", "false").lower() == "true")
    use_grounded_fallback: bool = field(default_factory=lambda: os.getenv("USE_GROUNDED_FALLBACK", "false").lower() == "true")
    use_hierarchical_retrieval: bool = field(default_factory=lambda: os.getenv("USE_HIERARCHICAL_RETRIEVAL", "false").lower() == "true")

    def __post_init__(self) -> None:
        if self.use_hierarchical_retrieval and not self.use_passage_ranking:
            raise ValueError("Hierarchical retrieval requires USE_PASSAGE_RANKING=true")
        if self.use_grounded_fallback and not self.use_passage_ranking:
            raise ValueError("Grounded fallback requires USE_PASSAGE_RANKING=true")
        if self.use_passage_ranking and (self.use_section_ranking or self.use_reranker):
            raise ValueError("Passage ranking replaces both section ranking and the BGE reranker")
        if self.top_k < 1 or self.max_tokens < 1:
            raise ValueError("TOP_K and MAX_TOKENS must be positive")
        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError("Chunk overlap must be smaller than chunk size")
        if self.dense_threshold is not None and not -1 <= self.dense_threshold <= 1:
            raise ValueError("DENSE_THRESHOLD must be a cosine similarity in [-1, 1]")

    @property
    def processed(self) -> Path:
        return self.root / "data" / "processed"

    @property
    def raw(self) -> Path:
        return self.root / "data" / "raw" / "fastapi_docs"

    @property
    def cache(self) -> Path:
        return self.root / "data" / "cache"


def load_settings() -> Settings:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env", override=False)
    return Settings()