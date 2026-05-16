# Design notes

## 1. Why cosine similarity?

We index documents in a dense vector space produced by a sentence-transformers
model (a local stand-in for Vertex AI's `textembedding-gecko`). The obvious
candidate metrics are cosine similarity and Euclidean (L2) distance, and we
use cosine. The reason has three threads to it, but they all point the same
direction.

Transformer sentence embeddings aren't strictly length-normalised by
construction - their L2 norm varies with sentence length, token frequencies,
and small numerical artefacts, and two passages can describe the same
concept while differing by 10-20% in norm. Cosine ignores that and compares
only the direction of the embedding, which is the part the model is actually
trained to make meaningful; Euclidean mixes "are they about the same thing?"
with "are they about it equally hard?", which is exactly the noise we want
to drop. The training story reinforces this: bi-encoders like
`all-MiniLM-L6-v2` and `textembedding-gecko` are typically trained with
contrastive losses that compare cosine similarities (or dot products on
unit-normalised vectors), so indexing on cosine keeps retrieval aligned with
the model's optimisation target.

In code, we normalise vectors once at ingest, so the in-memory store reduces
cosine to `matrix @ q.T` - we never compute angles, we only sort by dot
product. That detail also happens to be exactly what FAISS's `IndexFlatIP`
and Vertex AI's `DOT_PRODUCT_DISTANCE` measure on `UNIT_L2_NORM`-normalised
features, which is why the migration to Matching Engine in section 2 is
mechanical rather than algorithmic.

### When you would prefer Euclidean

Two practical cases. First, if you intentionally use the norm of the
embedding as a confidence signal (some retrieval models do this) - but the
models we use don't. Second, if you index something other than text: image
embeddings from a model whose output norm carries semantic weight, or
classical TF-IDF vectors where norm is informative. None of those apply here.

---

## 2. Migrating to Vertex AI Vector Search (Matching Engine)

The codebase is structured so the only things that need to change in
production are the implementations of two thin Protocols, `Embedder` and
`VectorStore`. Everything else - retrieval logic, query expansion,
benchmarking, tests - composes against the Protocols, not the concrete
implementations.

### 2.1 Embeddings: drop in `TextEmbeddingModel`

`VertexEmbeddingAdapter` already ships in `src/context_engine/embeddings.py`
and is the production swap-in for `SentenceTransformerEmbedder`. It calls
`vertexai.language_models.TextEmbeddingModel.from_pretrained(...)` and
L2-normalises the returned vectors so they drop straight into the same
in-memory store. The SDK is imported lazily inside `__post_init__` so it
isn't a runtime dependency; the test suite verifies the wiring against a
`sys.modules`-patched stub of `vertexai.language_models.TextEmbeddingModel`.

Production concerns the adapter has to handle:

- **Batching.** `gecko` has a per-call cap on inputs. Wrap calls in a batcher
  with adaptive batch sizes that backs off on `ResourceExhausted`.
- **Rate limits and retries.** 429s on regional endpoints are routine; use
  `tenacity` or the SDK's built-in retry with exponential backoff plus
  jitter, and surface budget exhaustion as a typed error so callers can
  shed load.
- **Cost and latency budget.** Every ingestion call is billed; cache
  embeddings keyed by `(model_version, sha256(text))` so re-ingestion of
  unchanged documents is free.
- **Versioning.** Pin the model name including its version suffix
  (`@003`, etc.) and treat a version upgrade as a full re-index -
  mixed-version embeddings in one index are silently wrong.

### 2.2 Vector store: `InMemoryVectorStore` -> Matching Engine

The interface stays the same; the storage moves out of the process. A
production adapter looks like:

```python
from google.cloud import aiplatform

class MatchingEngineStore:
    def __init__(self, index_endpoint_id: str, deployed_index_id: str) -> None:
        self._endpoint = aiplatform.MatchingEngineIndexEndpoint(index_endpoint_id)
        self._deployed_index_id = deployed_index_id

    def search(self, query_vector: np.ndarray, k: int = 3) -> list[Hit]:
        response = self._endpoint.find_neighbors(
            deployed_index_id=self._deployed_index_id,
            queries=[query_vector.tolist()],
            num_neighbors=k,
        )
        # Resolve the returned neighbour ids back to documents from the
        # application-side doc store (Firestore, BigQuery, etc).
        ...
```

Index configuration decisions:

- **Distance metric.** `DOT_PRODUCT_DISTANCE` on `UNIT_L2_NORM`-normalised
  features. This is the production form of the cosine metric we use locally
  - no algorithmic change required.
- **Algorithm.** `TreeAH` for sub-100ms p95 at >=1M vectors; the
  `leaf_node_embedding_count` and `leaf_nodes_to_search_percent` parameters
  are the main recall/latency dial.
- **Updates.** Streaming updates for low-volume ingestion; batch updates
  via a Cloud Storage manifest for the initial bulk load.
- **Sharding.** A single deployed index handles low-traffic apps; split by
  tenant or by document type once QPS or fanout demands it.

### 2.3 What stays in the application

Matching Engine returns nearest-neighbour ids and distances - not the
documents themselves. The application keeps owning the
`(doc_id -> document, metadata)` mapping. We'd put that in Firestore for
low-volume cases or BigQuery for analytical lookups, keyed by `doc_id`.
Retrieval becomes a three-hop call:

1. `embed(query)` via Vertex `TextEmbeddingModel`.
2. `find_neighbors(...)` via Matching Engine -> `[(doc_id, distance), ...]`.
3. `BatchGetDocuments(doc_ids)` from Firestore -> the actual text.

Each hop is separately failable and separately retryable. We add per-stage
deadlines and a single shared trace context so a slow retrieval is
attributable to the right hop in the dashboard.

### 2.4 Query expansion in production

`LexicalQueryExpander` exists for the offline benchmark. In production the
`VertexQueryExpander` in this repo is the real path; it calls
`vertexai.preview.generative_models.GenerativeModel` with a few-shot
prompt that returns a richer query. Two production additions before shipping:

- **Cost gate.** Expansion is a generation call per query. Cache by
  `sha256(query)` with a short TTL, and bypass expansion entirely for queries
  that already contain enough domain vocabulary (a static keyword check or a
  small classifier).
- **Safety net.** If expansion exceeds the retrieval p95 budget, cancel and
  fall back to raw retrieval. The benchmark in this repo makes the expected
  lift visible so you can pick a sensible budget per route.

---

## 3. Trade-offs we did not make

- We chose `all-MiniLM-L6-v2` (384 dims) for the local stand-in over a larger
  model. It's good enough to demonstrate the expansion lift and keeps the
  benchmark fast. Production would use `textembedding-gecko` (768 dims),
  which is roughly twice the storage and double the index build time but
  meaningfully better recall on technical text.
- We chose an exact NumPy search over FAISS for the local store. An
  `IndexFlatIP` would be functionally identical for <10k vectors; the
  abstraction supports swapping it in without touching anything else.
- The expansion mock is lexical rather than a small local LLM. A local
  expander would be more representative but adds a dependency that doesn't
  earn its keep in a take-home: the production path is a Vertex AI call,
  which is already covered by a mocked test.
