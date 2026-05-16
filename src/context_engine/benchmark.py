"""Run the Strategy A vs Strategy B benchmark and emit a Markdown report."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

from .corpus import documents, metadata
from .pipeline import RAGPipeline
from .store import Hit


QUERIES: list[str] = [
    "How does the system handle peak load?",
    "What happens if an entire region goes offline?",
    "How do we keep bad actors from hammering the API?",
    "How can engineers diagnose latency issues in production?",
]


@dataclass
class StrategyResult:
    rank: int
    doc_id: str
    tag: str
    score: float
    preview: str


@dataclass
class QueryComparison:
    query: str
    expanded_query: str
    strategy_a: list[StrategyResult]
    strategy_b: list[StrategyResult]


def run(k: int = 3, queries: Optional[list[str]] = None) -> list[QueryComparison]:
    pipeline = RAGPipeline.default()
    pipeline.ingest(documents(), metadata=metadata())

    queries = queries or QUERIES
    comparisons: list[QueryComparison] = []
    for query in queries:
        a_hits = pipeline.search(query, k=k, expand=False)
        b_hits = pipeline.search(query, k=k, expand=True)
        expanded = pipeline.expander.expand(query) if pipeline.expander else query

        comparisons.append(
            QueryComparison(
                query=query,
                expanded_query=expanded,
                strategy_a=[_to_result(rank, h) for rank, h in enumerate(a_hits, 1)],
                strategy_b=[_to_result(rank, h) for rank, h in enumerate(b_hits, 1)],
            )
        )
    return comparisons


def _to_result(rank: int, hit: Hit) -> StrategyResult:
    return StrategyResult(
        rank=rank,
        doc_id=hit.metadata.get("doc_id", ""),
        tag=hit.metadata.get("tag", ""),
        score=round(hit.score, 4),
        preview=_truncate(hit.document, 140),
    )


def _truncate(text: str, n: int) -> str:
    if len(text) <= n:
        return text
    return text[: n - 1].rstrip() + "…"


def to_markdown(comparisons: list[QueryComparison]) -> str:
    lines: list[str] = [
        "# Retrieval Benchmark: Strategy A vs Strategy B",
        "",
        "Each query is run twice against the same in-memory vector index built "
        "from the 10-paragraph technical corpus in `src/context_engine/corpus.py`.",
        "",
        "- **Strategy A - Raw Vector Search.** Embed the user's query "
        "verbatim and retrieve the top-3 cosine-nearest passages.",
        "- **Strategy B - AI-Enhanced Retrieval.** Pass the query "
        "through a (mocked) query-expansion model first, then embed and "
        "retrieve. The benchmark uses the deterministic `LexicalQueryExpander` "
        "so the output is reproducible; the production path is "
        "`VertexQueryExpander`, which is exercised under test against a "
        "mocked `vertexai.preview.generative_models.GenerativeModel`.",
        "",
        "Scores are cosine similarities in `[-1, 1]`; higher is better. "
        "Document previews are truncated to 140 characters.",
        "",
    ]

    for c in comparisons:
        lines.append(f"## Query: \"{c.query}\"")
        lines.append("")
        lines.append(f"**Expanded form (Strategy B input):** `{c.expanded_query}`")
        lines.append("")
        lines.append("### Strategy A - Raw vector search")
        lines.append("")
        lines.extend(_format_table(c.strategy_a))
        lines.append("")
        lines.append("### Strategy B - Query expansion + vector search")
        lines.append("")
        lines.extend(_format_table(c.strategy_b))
        lines.append("")
        lines.append(f"**Delta:** {_delta(c.strategy_a, c.strategy_b)}")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def _format_table(results: list[StrategyResult]) -> list[str]:
    rows = [
        "| Rank | Doc | Tag | Score | Preview |",
        "| ---: | --- | --- | ----: | --- |",
    ]
    for r in results:
        rows.append(
            f"| {r.rank} | `{r.doc_id}` | {r.tag} | {r.score:.4f} | {r.preview} |"
        )
    return rows


def _delta(a: list[StrategyResult], b: list[StrategyResult]) -> str:
    a_ids = [r.doc_id for r in a]
    b_ids = [r.doc_id for r in b]
    if a_ids == b_ids:
        return "Same documents in the same order."
    if set(a_ids) == set(b_ids):
        return f"Same documents, reordered ({' -> '.join(a_ids)} vs {' -> '.join(b_ids)})."

    added = [x for x in b_ids if x not in a_ids]
    removed = [x for x in a_ids if x not in b_ids]
    parts: list[str] = []
    if added:
        parts.append(f"Strategy B surfaces {', '.join(f'`{x}`' for x in added)}")
    if removed:
        parts.append(f"drops {', '.join(f'`{x}`' for x in removed)}")
    return "; ".join(parts) + "."


def to_json(comparisons: list[QueryComparison]) -> str:
    return json.dumps([asdict(c) for c in comparisons], indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the RAG strategy benchmark.")
    parser.add_argument("--output", type=Path, default=Path("retrieval_benchmark.md"))
    parser.add_argument("--format", choices=("markdown", "json"), default="markdown")
    parser.add_argument("--k", type=int, default=3)
    args = parser.parse_args()

    comparisons = run(k=args.k)
    rendered = to_markdown(comparisons) if args.format == "markdown" else to_json(comparisons)
    args.output.write_text(rendered)
    print(f"Wrote {len(comparisons)} comparisons to {args.output}")


if __name__ == "__main__":
    main()
