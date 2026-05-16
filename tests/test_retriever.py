"""Tests for the Retriever wrapper."""

from __future__ import annotations

import pytest

from context_engine.retriever import Retriever


def test_retrieve_without_expansion_returns_topk(embedder, store):
    docs = ["throughput and capacity", "completely unrelated text", "more capacity work"]
    store.add(docs, embedder.embed(docs))

    hits = Retriever(embedder=embedder, store=store).retrieve("capacity", k=2)
    assert len(hits) == 2
    assert "capacity" in hits[0].document


def test_retrieve_with_expansion_routes_through_the_expander(embedder, store):
    docs = ["throughput and capacity planning", "completely unrelated text"]
    store.add(docs, embedder.embed(docs))

    class StubExpander:
        def __init__(self) -> None:
            self.calls: list[str] = []

        def expand(self, q: str) -> str:
            self.calls.append(q)
            return "throughput capacity planning"

    expander = StubExpander()
    retriever = Retriever(embedder=embedder, store=store, expander=expander)

    hits = retriever.retrieve("peak load", k=1, expand=True)
    assert expander.calls == ["peak load"]
    assert hits[0].document == "throughput and capacity planning"


def test_expand_without_expander_raises(embedder, store):
    with pytest.raises(RuntimeError, match="expander"):
        Retriever(embedder=embedder, store=store).retrieve("anything", expand=True)


def test_raw_retrieval_does_not_call_expander(embedder, store):
    store.add(["doc"], embedder.embed(["doc"]))

    class StubExpander:
        def __init__(self) -> None:
            self.calls = 0

        def expand(self, q: str) -> str:
            self.calls += 1
            return q

    expander = StubExpander()
    Retriever(embedder=embedder, store=store, expander=expander).retrieve("doc", k=1)
    assert expander.calls == 0
