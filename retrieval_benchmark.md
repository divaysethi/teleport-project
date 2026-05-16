# Retrieval Benchmark: Strategy A vs Strategy B

Each query is run twice against the same in-memory vector index built from the 10-paragraph technical corpus in `src/context_engine/corpus.py`.

- **Strategy A - Raw Vector Search.** Embed the user's query verbatim and retrieve the top-3 cosine-nearest passages.
- **Strategy B - AI-Enhanced Retrieval.** Pass the query through a (mocked) query-expansion model first, then embed and retrieve. The benchmark uses the deterministic `LexicalQueryExpander` so the output is reproducible; the production path is `VertexQueryExpander`, which is exercised under test against a mocked `vertexai.preview.generative_models.GenerativeModel`.

Scores are cosine similarities in `[-1, 1]`; higher is better. Document previews are truncated to 140 characters.

## Query: "How does the system handle peak load?"

**Expanded form (Strategy B input):** `How does the system handle peak load? (related concepts: traffic surge, high concurrency, autoscaling, horizontal scaling, capacity planning, throughput, traffic, capacity, concurrent requests). A relevant answer would describe traffic surge, high concurrency, autoscaling, horizontal scaling, capacity planning, throughput, traffic, capacity, concurrent requests.`

### Strategy A - Raw vector search

| Rank | Doc | Tag | Score | Preview |
| ---: | --- | --- | ----: | --- |
| 1 | `atlas-00` | autoscaling | 0.4118 | Atlas Platform's elastic compute tier runs every service on Kubernetes and relies on the Horizontal Pod Autoscaler to add replicas when CPU… |
| 2 | `atlas-02` | caching | 0.4003 | A two-tier cache reduces backend pressure on hot endpoints. The edge tier is Redis Cluster running active-active per region with a TTL of 3… |
| 3 | `atlas-07` | multi-region | 0.3166 | Atlas runs active-active across two regions with traffic split 50/50 by a GeoDNS layer. State is replicated continuously through logical re… |

### Strategy B - Query expansion + vector search

| Rank | Doc | Tag | Score | Preview |
| ---: | --- | --- | ----: | --- |
| 1 | `atlas-00` | autoscaling | 0.4820 | Atlas Platform's elastic compute tier runs every service on Kubernetes and relies on the Horizontal Pod Autoscaler to add replicas when CPU… |
| 2 | `atlas-02` | caching | 0.4004 | A two-tier cache reduces backend pressure on hot endpoints. The edge tier is Redis Cluster running active-active per region with a TTL of 3… |
| 3 | `atlas-07` | multi-region | 0.3585 | Atlas runs active-active across two regions with traffic split 50/50 by a GeoDNS layer. State is replicated continuously through logical re… |

**Delta:** Same documents in the same order.

## Query: "What happens if an entire region goes offline?"

**Expanded form (Strategy B input):** `What happens if an entire region goes offline? (related concepts: multi-region, availability zone, failover, disaster recovery, outage, downtime, unavailable, regional failure). A relevant answer would describe multi-region, availability zone, failover, disaster recovery, outage, downtime, unavailable, regional failure.`

### Strategy A - Raw vector search

| Rank | Doc | Tag | Score | Preview |
| ---: | --- | --- | ----: | --- |
| 1 | `atlas-07` | multi-region | 0.4124 | Atlas runs active-active across two regions with traffic split 50/50 by a GeoDNS layer. State is replicated continuously through logical re… |
| 2 | `atlas-05` | progressive-delivery | 0.2861 | Deployments roll out as progressive canaries managed by Argo Rollouts. A new version receives 1 percent of traffic for 10 minutes; analysis… |
| 3 | `atlas-01` | database-sharding | 0.2829 | Customer state lives in a sharded Postgres deployment fronted by PgBouncer. Shards are partitioned by tenant_id with consistent hashing, an… |

### Strategy B - Query expansion + vector search

| Rank | Doc | Tag | Score | Preview |
| ---: | --- | --- | ----: | --- |
| 1 | `atlas-07` | multi-region | 0.3829 | Atlas runs active-active across two regions with traffic split 50/50 by a GeoDNS layer. State is replicated continuously through logical re… |
| 2 | `atlas-01` | database-sharding | 0.2804 | Customer state lives in a sharded Postgres deployment fronted by PgBouncer. Shards are partitioned by tenant_id with consistent hashing, an… |
| 3 | `atlas-06` | messaging | 0.2755 | Asynchronous workflows go through a Kafka cluster with three brokers per region and a replication factor of three. Producers use idempotent… |

**Delta:** Strategy B surfaces `atlas-06`; drops `atlas-05`.

## Query: "How do we keep bad actors from hammering the API?"

**Expanded form (Strategy B input):** `How do we keep bad actors from hammering the API? (related concepts: malicious traffic, abuse, DDoS, rate limiting, WAF, high request rate). A relevant answer would describe malicious traffic, abuse, DDoS, rate limiting, WAF, high request rate.`

### Strategy A - Raw vector search

| Rank | Doc | Tag | Score | Preview |
| ---: | --- | --- | ----: | --- |
| 1 | `atlas-08` | rate-limiting | 0.3543 | The public API is protected by a tiered rate limiter at the edge: a generous per-IP bucket, a stricter per-token bucket, and a per-endpoint… |
| 2 | `atlas-03` | auth | 0.2315 | Authentication uses short-lived OIDC tokens issued by the internal IdP, with mTLS between every service in the mesh. Service-to-service aut… |
| 3 | `atlas-06` | messaging | 0.2251 | Asynchronous workflows go through a Kafka cluster with three brokers per region and a replication factor of three. Producers use idempotent… |

### Strategy B - Query expansion + vector search

| Rank | Doc | Tag | Score | Preview |
| ---: | --- | --- | ----: | --- |
| 1 | `atlas-08` | rate-limiting | 0.4706 | The public API is protected by a tiered rate limiter at the edge: a generous per-IP bucket, a stricter per-token bucket, and a per-endpoint… |
| 2 | `atlas-03` | auth | 0.2548 | Authentication uses short-lived OIDC tokens issued by the internal IdP, with mTLS between every service in the mesh. Service-to-service aut… |
| 3 | `atlas-04` | observability | 0.2468 | Every request is traced with OpenTelemetry; spans are sampled head-based at 1 percent and tail-based for anything over 500ms or 5xx. Logs a… |

**Delta:** Strategy B surfaces `atlas-04`; drops `atlas-06`.

## Query: "How can engineers diagnose latency issues in production?"

**Expanded form (Strategy B input):** `How can engineers diagnose latency issues in production? (related concepts: debug, trace, telemetry, observability, p99 latency, tail latency, request duration, slow response). A relevant answer would describe debug, trace, telemetry, observability, p99 latency, tail latency, request duration, slow response.`

### Strategy A - Raw vector search

| Rank | Doc | Tag | Score | Preview |
| ---: | --- | --- | ----: | --- |
| 1 | `atlas-04` | observability | 0.3695 | Every request is traced with OpenTelemetry; spans are sampled head-based at 1 percent and tail-based for anything over 500ms or 5xx. Logs a… |
| 2 | `atlas-05` | progressive-delivery | 0.3189 | Deployments roll out as progressive canaries managed by Argo Rollouts. A new version receives 1 percent of traffic for 10 minutes; analysis… |
| 3 | `atlas-06` | messaging | 0.2845 | Asynchronous workflows go through a Kafka cluster with three brokers per region and a replication factor of three. Producers use idempotent… |

### Strategy B - Query expansion + vector search

| Rank | Doc | Tag | Score | Preview |
| ---: | --- | --- | ----: | --- |
| 1 | `atlas-04` | observability | 0.4029 | Every request is traced with OpenTelemetry; spans are sampled head-based at 1 percent and tail-based for anything over 500ms or 5xx. Logs a… |
| 2 | `atlas-05` | progressive-delivery | 0.3111 | Deployments roll out as progressive canaries managed by Argo Rollouts. A new version receives 1 percent of traffic for 10 minutes; analysis… |
| 3 | `atlas-02` | caching | 0.2131 | A two-tier cache reduces backend pressure on hot endpoints. The edge tier is Redis Cluster running active-active per region with a TTL of 3… |

**Delta:** Strategy B surfaces `atlas-02`; drops `atlas-06`.
