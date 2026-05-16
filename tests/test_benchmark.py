"""Tests for the benchmark renderer.

The renderer is exercised against fabricated `QueryComparison` objects so
we don't need the real sentence-transformers model here.
"""

from __future__ import annotations

import json

from context_engine.benchmark import (
    QueryComparison,
    StrategyResult,
    to_json,
    to_markdown,
)


def _make_comparison(query="q", expanded="q expanded"):
    a = [StrategyResult(1, "atlas-00", "autoscaling", 0.7123, "doc a")]
    b = [
        StrategyResult(1, "atlas-00", "autoscaling", 0.8901, "doc a"),
        StrategyResult(2, "atlas-01", "database-sharding", 0.5, "doc b"),
    ]
    return QueryComparison(query=query, expanded_query=expanded, strategy_a=a, strategy_b=b)


def test_markdown_includes_both_strategies_and_a_delta():
    md = to_markdown([_make_comparison()])

    assert "Strategy A" in md
    assert "Strategy B" in md
    assert "## Query: \"q\"" in md
    assert "Expanded form (Strategy B input):" in md
    assert "**Delta:**" in md
    assert "0.7123" in md
    assert "0.8901" in md


def test_markdown_delta_notes_unchanged_set():
    same = StrategyResult(1, "atlas-00", "x", 0.5, "p")
    c = QueryComparison(query="q", expanded_query="q", strategy_a=[same], strategy_b=[same])
    md = to_markdown([c])
    assert "Same documents" in md


def test_json_output_is_round_trippable():
    payload = json.loads(to_json([_make_comparison()]))
    assert payload[0]["query"] == "q"
    assert payload[0]["strategy_a"][0]["doc_id"] == "atlas-00"
    assert payload[0]["strategy_b"][1]["doc_id"] == "atlas-01"
