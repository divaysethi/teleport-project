"""Top-level orchestration for the Context-Aware Retrieval Engine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .embeddings import Embedder, SentenceTransformerEmbedder
from .expansion import LexicalQueryExpander, QueryExpander
from .retriever import Retriever
from .store import Hit, InMemoryVectorStore, VectorStore


@dataclass
class RAGPipeline:
    """End-to-end ingestion and retrieval entry point."""

    embedder: Embedder
    store: VectorStore
    expander: Optional[QueryExpander] = None

    @classmethod
    def default(cls) -> "RAGPipeline":
        return cls(
            embedder=SentenceTransformerEmbedder(),
            store=InMemoryVectorStore(),
            expander=LexicalQueryExpander(),
        )

    def ingest(self, documents: list[str], metadata: list[dict] | None = None) -> None:
        if not documents:
            return
        vectors = self.embedder.embed(documents)
        self.store.add(documents, vectors, metadata=metadata)

    def retriever(self) -> Retriever:
        return Retriever(self.embedder, self.store, self.expander)

    def search(self, query: str, k: int = 3, *, expand: bool = False) -> list[Hit]:
        return self.retriever().retrieve(query, k=k, expand=expand)
