"""Query expansion strategies.

Two implementations ship in this package:

* `VertexQueryExpander` — production path. Calls
  `vertexai.preview.generative_models.GenerativeModel` to rewrite the
  user's question into a richer, embedding-friendly form. The Vertex
  SDK is imported lazily inside `__post_init__` so the rest of the
  package runs without it; the unit tests exercise this class against
  a mocked SDK so the wiring is verified without a real API call.
* `LexicalQueryExpander` — offline, deterministic expander used by the
  benchmark so the strategy comparison is reproducible without network
  access. It maps domain phrases to synonyms and appends a HyDE-style
  hypothetical-answer sentence.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol


class QueryExpander(Protocol):
    def expand(self, query: str) -> str: ...


_DEFAULT_SYNONYMS: dict[str, list[str]] = {
    # load / scaling
    "peak load": [
        "traffic surge",
        "high concurrency",
        "autoscaling",
        "horizontal scaling",
        "capacity planning",
    ],
    "load": ["throughput", "traffic", "capacity", "concurrent requests"],
    "scale": ["autoscale", "horizontal scaling", "elasticity"],
    # reliability
    "region": ["multi-region", "availability zone", "failover", "disaster recovery"],
    "offline": ["outage", "downtime", "unavailable", "regional failure"],
    "down": ["outage", "failure", "unavailable"],
    # security / abuse
    "bad actors": ["malicious traffic", "abuse", "DDoS", "rate limiting", "WAF"],
    "hammering": ["high request rate", "DDoS", "abuse"],
    "abuse": ["rate limiting", "WAF", "API gateway", "credential stuffing"],
    # observability
    "diagnose": ["debug", "trace", "telemetry", "observability"],
    "latency": ["p99 latency", "tail latency", "request duration", "slow response"],
    "production issues": ["incident response", "on-call", "alerting", "tracing"],
}


@dataclass
class LexicalQueryExpander:
    """Deterministic, offline query expander used by the benchmark.

    Looks up domain phrases in `synonyms` and appends both a parenthetical
    list of related terms and a single HyDE-style sentence describing what
    a relevant answer would contain. Crude on purpose — it lets the demo
    show the value of expansion without a network round-trip.
    """

    synonyms: dict[str, list[str]] = field(
        default_factory=lambda: {k: list(v) for k, v in _DEFAULT_SYNONYMS.items()}
    )

    def expand(self, query: str) -> str:
        lower = query.lower()
        seen: set[str] = set()
        terms: list[str] = []
        for phrase, expansions in self.synonyms.items():
            if phrase in lower:
                for term in expansions:
                    if term not in seen:
                        seen.add(term)
                        terms.append(term)

        if not terms:
            return query

        joined = ", ".join(terms)
        return (
            f"{query} (related concepts: {joined}). "
            f"A relevant answer would describe {joined}."
        )


@dataclass
class VertexQueryExpander:
    """Production query expander — calls Vertex AI's Gemini.

    The SDK is imported lazily so this class can be instantiated only in
    environments that actually have `google-cloud-aiplatform` installed.
    The unit tests patch `sys.modules['vertexai.preview.generative_models']`
    to verify the call wiring.
    """

    PROMPT = (
        "Rewrite the following user question as a richer search query that "
        "includes the technical terms an engineer would use to describe the "
        "concepts involved. Return only the rewritten query, no preamble.\n\n"
        "Question: {query}\n"
        "Rewritten:"
    )

    model_name: str = "gemini-1.5-flash-001"

    def __post_init__(self) -> None:
        from vertexai.preview.generative_models import GenerativeModel

        self._model = GenerativeModel(self.model_name)

    def expand(self, query: str) -> str:
        response = self._model.generate_content(self.PROMPT.format(query=query))
        text = (getattr(response, "text", "") or "").strip()
        return text or query
