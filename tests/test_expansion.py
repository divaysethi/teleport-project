"""Unit tests for query expansion.

`VertexQueryExpander` calls into the Vertex AI SDK, which we don't want
running for real in a unit test. We patch
`sys.modules['vertexai.preview.generative_models']` so the SDK lookup
inside `__post_init__` resolves to a stub `GenerativeModel`, and verify
the wiring against that.
"""

from __future__ import annotations

import sys
from unittest.mock import MagicMock

import pytest

from context_engine.expansion import LexicalQueryExpander, VertexQueryExpander


def test_lexical_expander_injects_synonyms():
    out = LexicalQueryExpander().expand("How does the system handle peak load?")
    assert "autoscaling" in out
    assert "traffic surge" in out
    assert out.startswith("How does the system handle peak load?")


def test_lexical_expander_passes_through_when_no_term_matches():
    out = LexicalQueryExpander().expand("banana banana banana")
    assert out == "banana banana banana"


def test_lexical_expander_deduplicates_terms():
    expander = LexicalQueryExpander(synonyms={"load": ["throughput", "throughput"]})
    out = expander.expand("load")
    # "throughput" appears once in the parenthetical and once in the HyDE
    # sentence — but never duplicated inside either section.
    assert out.count("throughput") == 2


def _patch_vertex_sdk(monkeypatch, *, text: str):
    response = MagicMock(text=text)
    model_instance = MagicMock()
    model_instance.generate_content.return_value = response
    model_class = MagicMock(return_value=model_instance)

    fake_generative_models = MagicMock(GenerativeModel=model_class)
    fake_preview = MagicMock(generative_models=fake_generative_models)
    fake_vertexai = MagicMock(preview=fake_preview)

    monkeypatch.setitem(sys.modules, "vertexai", fake_vertexai)
    monkeypatch.setitem(sys.modules, "vertexai.preview", fake_preview)
    monkeypatch.setitem(
        sys.modules, "vertexai.preview.generative_models", fake_generative_models
    )
    return model_class, model_instance


def test_vertex_expander_invokes_generative_model_with_query(monkeypatch):
    model_class, model_instance = _patch_vertex_sdk(
        monkeypatch, text="autoscaling and elastic scaling"
    )

    expander = VertexQueryExpander(model_name="gemini-1.5-flash-001")
    out = expander.expand("How does the system handle peak load?")

    model_class.assert_called_once_with("gemini-1.5-flash-001")
    model_instance.generate_content.assert_called_once()
    sent_prompt = model_instance.generate_content.call_args[0][0]
    assert "How does the system handle peak load?" in sent_prompt
    assert out == "autoscaling and elastic scaling"


def test_vertex_expander_strips_whitespace_from_response(monkeypatch):
    _, _ = _patch_vertex_sdk(monkeypatch, text="  rewritten query  \n")
    assert VertexQueryExpander().expand("anything") == "rewritten query"


def test_vertex_expander_falls_back_to_original_on_empty_response(monkeypatch):
    _, _ = _patch_vertex_sdk(monkeypatch, text="")
    assert VertexQueryExpander().expand("question?") == "question?"
