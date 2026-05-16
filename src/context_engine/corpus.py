"""Sample technical corpus used by the benchmark.

Ten paragraphs describing fictional production systems at "Atlas Platform".
The phrasing deliberately favours the vocabulary an SRE or platform engineer
would use, which means short, generic user queries should benefit from
expansion — that's the lift the benchmark is designed to expose.
"""

from __future__ import annotations


CORPUS: list[str] = [
    # 0 — autoscaling
    "Atlas Platform's elastic compute tier runs every service on Kubernetes and "
    "relies on the Horizontal Pod Autoscaler to add replicas when CPU sustains "
    "above 70 percent or per-pod request concurrency exceeds 50. A separate "
    "Cluster Autoscaler then provisions additional nodes, and the warm pool "
    "keeps five idle nodes per zone so a traffic surge is absorbed within "
    "90 seconds.",
    # 1 — database
    "Customer state lives in a sharded Postgres deployment fronted by PgBouncer. "
    "Shards are partitioned by tenant_id with consistent hashing, and each "
    "shard runs a primary plus two synchronous replicas in different "
    "availability zones. Read traffic is fanned out to replicas by a libpq-"
    "aware proxy, which automatically retries against the primary on "
    "serialisation failures.",
    # 2 — caching
    "A two-tier cache reduces backend pressure on hot endpoints. The edge tier "
    "is Redis Cluster running active-active per region with a TTL of "
    "30 seconds, and a local in-process LRU absorbs the long tail. Cache "
    "stampedes are prevented by request coalescing: the first miss takes a "
    "singleflight lock while siblings wait on the in-flight result.",
    # 3 — auth
    "Authentication uses short-lived OIDC tokens issued by the internal IdP, "
    "with mTLS between every service in the mesh. Service-to-service "
    "authorisation is enforced by SPIFFE identities and OPA policies evaluated "
    "in a sidecar. There are no long-lived API keys: every workload identity "
    "rotates hourly and every action is signed and audit-logged.",
    # 4 — observability
    "Every request is traced with OpenTelemetry; spans are sampled head-based "
    "at 1 percent and tail-based for anything over 500ms or 5xx. Logs are "
    "structured JSON shipped through Vector to Loki, while RED metrics live "
    "in Prometheus with 30-day retention. On-call engineers diagnose slow "
    "endpoints by jumping from a Grafana alert straight into the matching "
    "trace.",
    # 5 — progressive delivery
    "Deployments roll out as progressive canaries managed by Argo Rollouts. A "
    "new version receives 1 percent of traffic for 10 minutes; analysis "
    "templates compare its error rate and p99 latency against the stable "
    "baseline, and the rollout is paused automatically if either regresses by "
    "more than 10 percent. All changes go through the same CI pipeline with "
    "unit, integration, and contract tests.",
    # 6 — messaging
    "Asynchronous workflows go through a Kafka cluster with three brokers per "
    "region and a replication factor of three. Producers use idempotent writes "
    "and transactions to give us exactly-once semantics, and consumers commit "
    "offsets only after side effects so a retry never duplicates state. A "
    "dead-letter topic captures poison messages for human review.",
    # 7 — multi-region failover
    "Atlas runs active-active across two regions with traffic split 50/50 by a "
    "GeoDNS layer. State is replicated continuously through logical "
    "replication for Postgres and MirrorMaker for Kafka, with an RPO under "
    "five seconds. If a region becomes unhealthy, the GSLB shifts traffic to "
    "the surviving region within 30 seconds and the on-call team executes the "
    "documented runbook.",
    # 8 — rate limiting / abuse
    "The public API is protected by a tiered rate limiter at the edge: a "
    "generous per-IP bucket, a stricter per-token bucket, and a per-endpoint "
    "global cap. Cloudflare's WAF blocks known-bad ASNs and applies "
    "behavioural challenges to suspicious clients. Credential stuffing "
    "attempts trigger an exponential backoff on the affected account plus a "
    "CAPTCHA on retry.",
    # 9 — encryption / compliance
    "All customer data is encrypted at rest with envelope encryption: "
    "per-tenant data keys are wrapped by a regional KMS key that rotates "
    "every 90 days. PII fields are additionally tokenised through a dedicated "
    "vault service so operational systems never see raw values, which keeps "
    "the audit boundary small for SOC 2 and HIPAA compliance.",
]


TAGS: list[str] = [
    "autoscaling",
    "database-sharding",
    "caching",
    "auth",
    "observability",
    "progressive-delivery",
    "messaging",
    "multi-region",
    "rate-limiting",
    "encryption",
]


def documents() -> list[str]:
    return list(CORPUS)


def metadata() -> list[dict]:
    return [{"tag": tag, "doc_id": f"atlas-{i:02d}"} for i, tag in enumerate(TAGS)]
