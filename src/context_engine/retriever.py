"""Retrieval orchestration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .embeddings import Embedder
from .expansion import QueryExpander
from .store import Hit, VectorStore


@dataclass
class Retriever:
    """Composes an embedder + a vector store into a retrieval API.

    `retrieve(..., expand=True)` runs the query through the expander
    before embedding (Strategy B); `expand=False` is the raw path
    (Strategy A). The two strategies share everything else, which is
    the whole point of the comparison.
    """

    embedder: Embedder
    store: VectorStore
    expander: Optional[QueryExpander] = None

    def retrieve(self, query: str, k: int = 3, *, expand: bool = False) -> list[Hit]:
        if expand and self.expander is None:
            raise RuntimeError("expand=True requires a query expander")

        text = self.expander.expand(query) if expand else query
        vector = self.embedder.embed([text])[0]
        return self.store.search(vector, k=k)
