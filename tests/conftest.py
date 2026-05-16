"""Shared pytest fixtures."""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from context_engine.pipeline import RAGPipeline
from context_engine.store import InMemoryVectorStore


class HashingEmbedder:
    """Deterministic embedder used by the test suite.

    Hashes each whitespace-separated token to a stable index in a small
    bag-of-words-style vector. Cheap, model-free, and good enough to
    produce overlapping vectors for semantically overlapping text.
    """

    def __init__(self, dim: int = 64) -> None:
        self.dimension = dim

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)
        vectors = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in text.lower().split():
                h = int(hashlib.sha1(token.encode()).hexdigest(), 16)
                vectors[row, h % self.dimension] += 1.0
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return vectors / norms


@pytest.fixture
def embedder() -> HashingEmbedder:
    return HashingEmbedder()


@pytest.fixture
def store() -> InMemoryVectorStore:
    return InMemoryVectorStore()


@pytest.fixture
def pipeline(embedder, store) -> RAGPipeline:
    return RAGPipeline(embedder=embedder, store=store, expander=None)
