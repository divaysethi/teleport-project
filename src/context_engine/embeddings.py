"""Text embedding adapters.

The production path uses sentence-transformers locally as a stand-in for
Vertex AI's `textembedding-gecko`. The underlying model is imported lazily
inside `__post_init__` so the rest of the package, and the test suite,
can run without sentence-transformers installed.

The single contract every embedder satisfies is:

    embed(texts: list[str]) -> np.ndarray  # shape (len(texts), dimension)

Vectors are returned L2-normalised so cosine similarity reduces to a dot
product downstream. See `docs/design.md` for why.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class Embedder(Protocol):
    """Anything that turns a batch of strings into a fixed-size matrix."""

    dimension: int

    def embed(self, texts: list[str]) -> np.ndarray: ...


@dataclass
class SentenceTransformerEmbedder:
    """sentence-transformers backed embedder.

    Mirrors the shape of the Vertex AI `textembedding-gecko` adapter that
    would replace it in production: one method (`embed`) returning a
    `(n, dimension)` float32 matrix of unit-norm vectors.
    """

    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"

    def __post_init__(self) -> None:
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(self.model_name)
        # sentence-transformers >=3 renamed the method; keep working on both.
        dim_fn = getattr(
            self._model,
            "get_embedding_dimension",
            None,
        ) or self._model.get_sentence_embedding_dimension
        self.dimension = int(dim_fn())

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)
        vectors = self._model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return vectors.astype(np.float32, copy=False)


@dataclass
class VertexEmbeddingAdapter:
    """Production embedder that calls `vertexai.language_models.TextEmbeddingModel`."""

    model_name: str = "textembedding-gecko@003"
    dimension: int = 768  # gecko@003

    def __post_init__(self) -> None:
        from vertexai.language_models import TextEmbeddingModel

        self._model = TextEmbeddingModel.from_pretrained(self.model_name)

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)
        embeddings = self._model.get_embeddings(texts)
        vectors = np.array([e.values for e in embeddings], dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return vectors / norms
