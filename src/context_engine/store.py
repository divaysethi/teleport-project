"""In-memory vector store with cosine similarity search.

The `VectorStore` Protocol is intentionally narrow so the local NumPy
implementation can be swapped for FAISS (`IndexFlatIP` on unit-normalised
vectors) or, in production, Vertex AI Vector Search (Matching Engine with
`DOT_PRODUCT_DISTANCE` on `UNIT_L2_NORM` feature norms) without touching
anything upstream.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class Hit:
    index: int
    document: str
    score: float
    metadata: dict


class VectorStore(Protocol):
    def add(
        self,
        documents: list[str],
        vectors: np.ndarray,
        metadata: list[dict] | None = None,
    ) -> None: ...

    def search(self, query_vector: np.ndarray, k: int = 3) -> list[Hit]: ...

    def __len__(self) -> int: ...


@dataclass
class InMemoryVectorStore:
    """NumPy-backed vector store using cosine similarity.

    Vectors are kept L2-normalised so cosine reduces to `matrix @ q.T`.
    `argpartition` finds the top-k in O(n); the partial result is then
    sorted for stable ranking.
    """

    _matrix: np.ndarray = field(init=False)
    _documents: list[str] = field(default_factory=list)
    _metadata: list[dict] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._matrix = np.empty((0, 0), dtype=np.float32)

    def add(
        self,
        documents: list[str],
        vectors: np.ndarray,
        metadata: list[dict] | None = None,
    ) -> None:
        if len(documents) != len(vectors):
            raise ValueError("documents and vectors must align")
        if metadata is not None and len(metadata) != len(documents):
            raise ValueError("metadata must align with documents")

        vectors = _ensure_normalised(np.asarray(vectors, dtype=np.float32))
        if self._matrix.size == 0:
            self._matrix = vectors
        else:
            if vectors.shape[1] != self._matrix.shape[1]:
                raise ValueError("embedding dimension mismatch")
            self._matrix = np.vstack([self._matrix, vectors])

        self._documents.extend(documents)
        self._metadata.extend(metadata if metadata is not None else [{} for _ in documents])

    def search(self, query_vector: np.ndarray, k: int = 3) -> list[Hit]:
        if not self._documents:
            return []

        q = _ensure_normalised(np.asarray(query_vector, dtype=np.float32).reshape(1, -1))
        scores = (self._matrix @ q.T).ravel()

        k = min(k, len(self._documents))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]

        return [
            Hit(int(i), self._documents[i], float(scores[i]), self._metadata[i])
            for i in top
        ]

    def __len__(self) -> int:
        return len(self._documents)


def _ensure_normalised(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return vectors / norms
