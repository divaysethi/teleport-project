"""Unit tests for the embedding adapters.

The real sentence-transformers model would slow tests down by a few
seconds per invocation and require a network download on first run.
We patch `sys.modules['sentence_transformers']` so the embedder
exercises its full code path against a stub.

`VertexEmbeddingAdapter` calls into `vertexai.language_models.TextEmbeddingModel`
which is not a runtime dependency; the tests below patch the SDK in
`sys.modules` so the production wiring is verified without a real API
call (and without the SDK installed).
"""

from __future__ import annotations

import sys
from unittest.mock import MagicMock

import numpy as np
import pytest

from context_engine.embeddings import SentenceTransformerEmbedder, VertexEmbeddingAdapter


def _patch_sentence_transformers(monkeypatch, *, dim: int, encode_return: np.ndarray):
    fake_model = MagicMock()
    fake_model.get_embedding_dimension.return_value = dim
    fake_model.get_sentence_embedding_dimension.return_value = dim
    fake_model.encode.return_value = encode_return
    fake_module = MagicMock(SentenceTransformer=MagicMock(return_value=fake_model))
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)
    return fake_model


def test_embed_returns_float32_matrix_of_correct_shape(monkeypatch):
    expected = np.array([[0.1, 0.2, 0.3, 0.4]], dtype=np.float32)
    model = _patch_sentence_transformers(monkeypatch, dim=4, encode_return=expected)

    embedder = SentenceTransformerEmbedder()
    out = embedder.embed(["hello"])

    assert embedder.dimension == 4
    assert out.dtype == np.float32
    assert out.shape == (1, 4)
    np.testing.assert_allclose(out, expected)


def test_embed_requests_normalised_vectors(monkeypatch):
    model = _patch_sentence_transformers(
        monkeypatch,
        dim=4,
        encode_return=np.zeros((1, 4), dtype=np.float32),
    )
    SentenceTransformerEmbedder().embed(["hi"])

    _, kwargs = model.encode.call_args
    assert kwargs.get("normalize_embeddings") is True
    assert kwargs.get("show_progress_bar") is False


def test_embed_short_circuits_on_empty_input(monkeypatch):
    model = _patch_sentence_transformers(
        monkeypatch,
        dim=4,
        encode_return=np.zeros((0, 4), dtype=np.float32),
    )

    out = SentenceTransformerEmbedder().embed([])

    assert out.shape == (0, 4)
    model.encode.assert_not_called()


# ---------------------------------------------------------------------------
# VertexEmbeddingAdapter — mocks vertexai.language_models.TextEmbeddingModel.
# ---------------------------------------------------------------------------


def _patch_vertex_text_embedding(monkeypatch, *, values_per_call: list[list[float]]):
    """Wire a fake `vertexai.language_models` module into sys.modules."""

    embeddings = [MagicMock(values=v) for v in values_per_call]
    model_instance = MagicMock()
    model_instance.get_embeddings.return_value = embeddings
    model_class = MagicMock()
    model_class.from_pretrained.return_value = model_instance

    fake_language_models = MagicMock(TextEmbeddingModel=model_class)
    fake_vertexai = MagicMock(language_models=fake_language_models)

    monkeypatch.setitem(sys.modules, "vertexai", fake_vertexai)
    monkeypatch.setitem(sys.modules, "vertexai.language_models", fake_language_models)
    return model_class, model_instance


def test_vertex_adapter_loads_pretrained_model_by_name(monkeypatch):
    model_class, _ = _patch_vertex_text_embedding(
        monkeypatch, values_per_call=[[1.0, 0.0, 0.0]]
    )

    VertexEmbeddingAdapter(model_name="textembedding-gecko@003")

    model_class.from_pretrained.assert_called_once_with("textembedding-gecko@003")


def test_vertex_adapter_embed_returns_normalised_float32_matrix(monkeypatch):
    _, instance = _patch_vertex_text_embedding(
        monkeypatch,
        values_per_call=[[3.0, 0.0, 0.0], [0.0, 4.0, 0.0]],
    )

    out = VertexEmbeddingAdapter().embed(["a", "b"])

    instance.get_embeddings.assert_called_once_with(["a", "b"])
    assert out.dtype == np.float32
    assert out.shape == (2, 3)
    # Each row should be unit-norm.
    np.testing.assert_allclose(np.linalg.norm(out, axis=1), [1.0, 1.0], atol=1e-5)


def test_vertex_adapter_empty_input_skips_sdk_call(monkeypatch):
    _, instance = _patch_vertex_text_embedding(monkeypatch, values_per_call=[])

    out = VertexEmbeddingAdapter().embed([])

    instance.get_embeddings.assert_not_called()
    assert out.shape == (0, VertexEmbeddingAdapter.dimension)
