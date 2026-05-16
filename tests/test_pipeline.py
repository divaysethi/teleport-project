"""End-to-end pipeline tests with injected components."""

from __future__ import annotations

from context_engine.corpus import documents, metadata
from context_engine.expansion import LexicalQueryExpander
from context_engine.pipeline import RAGPipeline
from context_engine.store import InMemoryVectorStore


def test_ingest_then_search_returns_topk_with_metadata(embedder):
    pipeline = RAGPipeline(
        embedder=embedder,
        store=InMemoryVectorStore(),
        expander=LexicalQueryExpander(),
    )
    pipeline.ingest(documents(), metadata=metadata())

    assert len(pipeline.store) == len(documents())

    hits = pipeline.search("autoscaling and capacity", k=3)
    assert len(hits) == 3
    assert all(h.metadata.get("doc_id", "").startswith("atlas-") for h in hits)


def test_corpus_metadata_aligns_with_documents():
    docs = documents()
    meta = metadata()
    assert len(docs) == len(meta) == 10
    assert all({"doc_id", "tag"} <= set(m) for m in meta)


def test_expand_flag_routes_through_expander(embedder):
    class TrackingExpander:
        def __init__(self) -> None:
            self.calls: list[str] = []

        def expand(self, q: str) -> str:
            self.calls.append(q)
            return q + " expansion"

    expander = TrackingExpander()
    pipeline = RAGPipeline(
        embedder=embedder,
        store=InMemoryVectorStore(),
        expander=expander,
    )
    pipeline.ingest(["doc"])

    pipeline.search("hello", expand=False)
    assert expander.calls == []

    pipeline.search("hello", expand=True)
    assert expander.calls == ["hello"]


def test_empty_ingest_is_a_noop(embedder):
    pipeline = RAGPipeline(embedder=embedder, store=InMemoryVectorStore())
    pipeline.ingest([])
    assert len(pipeline.store) == 0
