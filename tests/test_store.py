"""Unit tests for the in-memory vector store."""

from __future__ import annotations

import numpy as np
import pytest

from context_engine.store import InMemoryVectorStore


def _unit(*xs: float) -> np.ndarray:
    v = np.array(xs, dtype=np.float32)
    return v / np.linalg.norm(v)


def test_search_returns_topk_ordered_by_score():
    store = InMemoryVectorStore()
    store.add(
        ["a", "b", "c"],
        np.stack([_unit(1.0, 0.0), _unit(0.0, 1.0), _unit(0.7, 0.7)]),
    )

    hits = store.search(_unit(1.0, 0.0), k=2)
    assert [h.document for h in hits] == ["a", "c"]
    assert hits[0].score == pytest.approx(1.0, abs=1e-5)
    assert hits[0].score > hits[1].score


def test_search_on_empty_store_returns_empty_list():
    store = InMemoryVectorStore()
    assert store.search(np.array([1.0, 0.0]), k=3) == []


def test_add_rejects_mismatched_dimensions():
    store = InMemoryVectorStore()
    store.add(["a"], np.array([[1.0, 0.0]]))
    with pytest.raises(ValueError, match="dimension"):
        store.add(["b"], np.array([[1.0, 0.0, 0.0]]))


def test_add_rejects_misaligned_metadata():
    store = InMemoryVectorStore()
    with pytest.raises(ValueError, match="metadata"):
        store.add(["a", "b"], np.array([[1.0, 0.0], [0.0, 1.0]]), metadata=[{}])


def test_add_rejects_misaligned_documents_and_vectors():
    store = InMemoryVectorStore()
    with pytest.raises(ValueError, match="align"):
        store.add(["a", "b"], np.array([[1.0, 0.0]]))


def test_metadata_round_trip():
    store = InMemoryVectorStore()
    store.add(["a"], np.array([[1.0, 0.0]]), metadata=[{"doc_id": "x"}])
    hit = store.search(np.array([1.0, 0.0]), k=1)[0]
    assert hit.metadata == {"doc_id": "x"}


def test_k_is_capped_to_store_size():
    store = InMemoryVectorStore()
    store.add(["a", "b"], np.array([[1.0, 0.0], [0.0, 1.0]]))
    assert len(store.search(np.array([1.0, 0.0]), k=10)) == 2


def test_normalisation_makes_score_a_pure_cosine():
    store = InMemoryVectorStore()
    store.add(["a"], np.array([[2.0, 0.0]]))  # non-unit input
    hit = store.search(np.array([5.0, 0.0]), k=1)[0]
    assert hit.score == pytest.approx(1.0, abs=1e-5)


def test_len_reflects_ingested_count():
    store = InMemoryVectorStore()
    assert len(store) == 0
    store.add(["a", "b"], np.array([[1.0, 0.0], [0.0, 1.0]]))
    assert len(store) == 2
