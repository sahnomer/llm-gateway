# llm-gateway

An OpenAI-compatible LLM gateway in Rust. It sits between your applications and
Amazon Bedrock, Anthropic, OpenAI and self-hosted OpenAI-compatible servers (vLLM,
Ollama). It handles routing, fallback, retries, circuit breaking, rate limits, budgets,
caching and PII redaction, and it emits enough telemetry to answer the question every
platform team gets: **"the LLM is down. Is it really?"**

The design follows one idea from the scenario catalog ([`scenarios/`](scenarios/SCHEMA.md)): **one symptom, many root causes.**
"The assistant is failing" can mean upstream throttling, a latency regression, a retired
model, or a team that spent its budget. The gateway handles each case differently, and it
labels each response so that people and agents (for example an SRE assistant reading the logs) can tell the cases apart:
`x-llm-gateway-error-source: upstream | budget | rate_limit | gateway`.

## Features

| Area | What you get |
|---|---|
| API | `POST /v1/chat/completions` (unary and SSE streaming, tools / tool calls, `stream_options.include_usage`), `GET /v1/models` filtered per key |
| Providers | Bedrock **Converse / ConverseStream** (official `aws-sdk-bedrockruntime`), Anthropic **Messages** (incl. streaming tool use), any **OpenAI-compatible** endpoint. All translate to and from one canonical model behind a `Provider` trait |
| Routing | Config-defined aliases with ordered targets; strategies `ordered`, `weighted`, `latency` (EWMA); fallback on 429 / 5xx / timeouts / connection errors / Bedrock `ThrottlingException`, `ServiceUnavailableException`, `ModelNotReadyException`; full-jitter retries that honour `Retry-After`; end-to-end deadline |
| Resilience | Per-provider circuit breaker (closed, open, half-open), separate first-token timeout for streams, fallback is allowed until the first token is sent |
| Controls | Virtual API keys per team/app (stored as SHA-256), token-bucket limits (requests/min and tokens/min), monthly budgets with soft warning and hard or soft enforcement, exact-match response cache (in-memory TTL behind a `ResponseCache` trait), regex PII redaction hook (`PromptHook` trait) |
| FinOps | Token accounting, pricing table, cost per key / team / model, `GET /admin/usage` |
| Observability | Prometheus metrics (requests, latency, **TTFT**, tokens, cost, fallbacks, retries, breaker state, cache hit/saved USD, budget), OpenTelemetry traces with **GenAI semantic conventions**, structured JSON access log (one line per request) |
| Operations | Config hot reload (file watch, validated, atomic swap, previous config keeps serving on error), `POST /admin/reload`, graceful shutdown, Dockerfile (distroless, non-root), Kubernetes manifests |

## Architecture

```mermaid
flowchart LR
    subgraph Clients
        A1[App / SDK<br/>OpenAI client]
        A2[Agents]
    end

    subgraph GW[llm-gateway]
        direction TB
        API[axum API<br/>/v1/chat/completions<br/>/v1/models]
        AUTH[Virtual key auth]
        CTRL[Controls<br/>budget, rate limit,<br/>PII redaction, cache]
        ROUTE[Router / Executor<br/>ordered, weighted, latency<br/>retries + backoff]
        CB[Circuit breakers<br/>per provider]
        ACC[Accounting<br/>tokens, cost, usage]
        CFG[(Config<br/>TOML, hot reload)]
        API --> AUTH --> CTRL --> ROUTE
        ROUTE <--> CB
        ROUTE --> ACC
        CFG -.ArcSwap.-> ROUTE
    end

    subgraph Providers
        BR[Amazon Bedrock<br/>Converse / ConverseStream]
        AN[Anthropic<br/>Messages API]
        OA[OpenAI-compatible<br/>OpenAI, vLLM, Ollama]
    end

    A1 & A2 --> API
    ROUTE -->|primary| BR
    ROUTE -->|fallback| AN
    ROUTE --> OA

    ACC --> PROM[(Prometheus<br/>/metrics)]
    ACC --> LOGS[(JSON access log<br/>stdout)]
    ROUTE --> OTEL[(OTel collector<br/>GenAI spans)]
    LOGS & PROM --> SRE[SRE agent]
```

Request flow: authenticate, check model allow-list, check budget, check rate limit,
run prompt hooks (redaction), look up cache, then the executor tries targets (with retries,
breaker admission and the deadline). After the call it records usage and cost, fills the
cache, and writes metrics and the access log. Configuration lives in an `ArcSwap<Runtime>`
that is rebuilt on reload. Breakers, latency stats, rate-limit buckets, usage, cache and
metrics live in `Shared` state, so a reload does not reset them.

### Code layout

```
src/
  api/          axum handlers: chat (JSON + SSE), models, admin, metrics, health
  wire/         OpenAI wire types <-> canonical
  canonical.rs  provider-neutral request/response/stream events
  providers/    Provider trait + bedrock.rs, anthropic.rs, openai_compat.rs, sse.rs
  routing/      executor (retries, fallback), breaker.rs, strategy.rs (weighted/latency/backoff)
  controls/     ratelimit.rs, budget.rs (UsageStore trait), cache.rs (ResponseCache trait), redact.rs
  gateway.rs    request pipeline, streaming finalizer, accounting
  telemetry/    metrics.rs, genai.rs (semconv names), access_log.rs, tracing/OTLP init
  config.rs     typed config + validation
  reload.rs     file watcher
```

## Quickstart

Requirements: Rust 1.95+ (tested on 1.100). For a real backend you only need Ollama
locally. Nothing below calls a paid API.

```bash
# 1. Validate the example config
cargo run -- --config config/example.toml check

# 2. Start the gateway (watches the config file for changes)
LLM_GATEWAY_ADMIN_TOKEN=change-me cargo run --release -- --config config/example.toml serve

# 3. Run a local model (the `local` alias routes to ollama/llama3.2)
ollama pull llama3.2

# 4. Use it like OpenAI
curl -s localhost:8080/v1/chat/completions \
  -H 'Authorization: Bearer sk-local-dev' \
  -H 'Content-Type: application/json' \
  -d '{"model":"local","messages":[{"role":"user","content":"Say hi in five words"}]}' -i

# Streaming
curl -N localhost:8080/v1/chat/completions -H 'Authorization: Bearer sk-local-dev' \
  -d '{"model":"local","stream":true,"stream_options":{"include_usage":true},
       "messages":[{"role":"user","content":"Count to 5"}]}'

# Models this key may use, usage and cost, provider/breaker state, metrics
curl -s localhost:8080/v1/models -H 'Authorization: Bearer sk-local-dev'
curl -s localhost:8080/admin/usage -H 'Authorization: Bearer change-me'
curl -s localhost:8080/admin/providers -H 'Authorization: Bearer change-me'
curl -s localhost:8080/metrics | grep llm_gateway_
```

Any OpenAI SDK works by pointing `base_url` at `http://localhost:8080/v1` and using a virtual
key as the API key.

Issue a key: `cargo run -- hash-key sk-my-new-key` prints the SHA-256 to put in
`key_sha256`. Plain-text `key = "..."` is accepted for local development only.

### Docker and Kubernetes

```bash
docker build -t llm-gateway:dev .
docker run --rm -p 8080:8080 -v $PWD/config:/etc/llm-gateway:ro \
  -e LLM_GATEWAY_CONFIG=/etc/llm-gateway/example.toml llm-gateway:dev

kubectl apply -k deploy/k8s   # namespace, SA (IRSA), ConfigMap, Deployment, Service, HPA, PDB
```

The manifests are plain YAML that is ready to template with Helm: restricted Pod Security,
read-only root filesystem, dropped capabilities, zone spread, probes on `/readyz` and
`/healthz`, and Prometheus scrape annotations (an optional `ServiceMonitor` is included).
The ConfigMap is mounted as a directory, so `kubectl apply` of a new config is hot-reloaded
without a restart. Bedrock credentials come from IRSA or EKS Pod Identity. No static AWS keys.

## Configuration

See [`config/example.toml`](config/example.toml) for the full annotated file. In short:

```toml
[providers.bedrock-us]
kind = "bedrock"                 # bedrock | anthropic | openai
region = "us-east-1"
first_token_timeout_ms = 8000
breaker = { failure_threshold = 5, open_ms = 30000 }

[[models]]
alias = "smart"
strategy = "ordered"             # ordered | weighted | latency
targets = [
  { provider = "bedrock-us", model = "global.anthropic.claude-sonnet-5-5" },
  { provider = "anthropic",  model = "claude-sonnet-5-5" },
]

[pricing]
"claude-sonnet-5-5" = { input_per_mtok = 2.0, output_per_mtok = 10.0 }

[[keys]]
name = "search-team"
team = "search"
key_sha256 = "..."
allowed_models = ["smart", "fast"]
rate_limit = { requests_per_minute = 600, tokens_per_minute = 400000 }
budget = { monthly_usd = 2000.0, soft_limit_pct = 80.0, enforcement = "hard" }
```

Error classes and what the router does with them:

| Upstream error | Retry same target | Fall back | Counts toward breaker |
|---|---|---|---|
| 429 / `ThrottlingException` | yes (honours `Retry-After`) | yes | yes |
| 5xx, 529 overloaded, `ServiceUnavailableException`, timeout, connection | yes | yes | yes |
| 404 / retired model (`ResourceNotFoundException`, "end of its life") | no | yes | **no**: the provider is healthy |
| 401/403 credentials | no | yes | no |
| 400 invalid request | no | **no**: another provider would reject it too | no |

## Errors: budget is not an outage

All errors use the OpenAI error envelope plus `source` and `attempts`, and carry the
`x-llm-gateway-error-source` header.

| HTTP | `error.code` | source | Meaning |
|---|---|---|---|
| 401 | `invalid_api_key` | gateway | unknown virtual key |
| 403 | `model_not_allowed` | gateway | key may not use this alias |
| 404 | `model_not_found` | gateway | unknown alias |
| 400 | `invalid_request` | gateway | malformed request |
| 402 | `budget_exceeded` | **budget** | monthly budget spent, includes `budget.{spent_usd,limit_usd,resets_at}`; message says "not a provider outage" |
| 429 | `rate_limit_exceeded` | **rate_limit** | gateway quota for this key, with `Retry-After` |
| 502 | `upstream_model_not_found` | upstream | the configured model id is unknown or retired at the provider |
| 503 | `upstream_unavailable` | upstream | every target failed or has an open circuit, with `Retry-After` when breakers are open |
| 504 | `upstream_timeout` | upstream | deadline exceeded |
| 4xx | `upstream_rejected_request` | upstream | provider rejected the request (passed through) |

Successful responses carry `x-request-id`, `x-llm-gateway-provider`, `-model`, `-attempts`,
`-fallback`, `-cache` and, near the limit, `x-llm-gateway-budget-warning`.

## Observability

**Metrics** (`/metrics`, prefix `llm_gateway_`): `requests_total{key,model,status,code}`,
`request_duration_seconds`, `time_to_first_token_seconds{provider,model}`,
`upstream_requests_total{provider,model,outcome}`, `upstream_duration_seconds`,
`tokens_total{key,model,direction}`, `cost_usd_total{key,model}`,
`fallbacks_total{model,from_provider,reason}`, `retries_total`, `breaker_state` (0 closed,
1 open, 2 half-open), `breaker_transitions_total`, `cache_requests_total{result}`,
`cache_saved_usd_total`, `rate_limited_total`, `budget_rejections_total`,
`budget_spent_usd`, `budget_limit_usd`, `redactions_total`, `unpriced_requests_total`,
`config_reloads_total{result}`.

**Traces** (set `telemetry.otlp_endpoint`, OTLP/HTTP): one server span `chat {alias}` per
request and one client span `chat {model}` per upstream attempt, using the OpenTelemetry
GenAI semantic conventions: `gen_ai.operation.name`, `gen_ai.system`,
`gen_ai.provider.name`, `gen_ai.request.model`, `gen_ai.request.max_tokens`,
`gen_ai.request.temperature`, `gen_ai.response.model`, `gen_ai.response.id`,
`gen_ai.response.finish_reasons`, `gen_ai.usage.input_tokens`,
`gen_ai.usage.output_tokens`, `error.type`. Prompt and completion content are never recorded.

**Access log** (stdout, one JSON object per request): `request_id`, `key`, `team`, `model`,
`provider`, `provider_model`, `status`, `error_code`, `error_source`, `stream`, `cache`,
`attempts[] {provider, model, outcome, status, upstream_code, latency_ms}`, `fallback`,
`latency_ms`, `ttft_ms`, `input_tokens`, `output_tokens`, `cost_usd`, `budget_spent_usd`,
`budget_limit_usd`, `redactions`. Diagnostic logs go to stderr, so pipelines can route
them separately.

## Benchmark: gateway overhead

`cargo bench --bench overhead -- 20000 32` starts an in-process mock OpenAI-compatible
provider that answers instantly, plus two gateways in front of it. It sends the same chat
request directly and through each gateway (interleaved, keep-alive HTTP/1.1, loopback), so
the difference is what the gateway adds: auth, JSON parse, controls, routing, translation,
accounting, metrics and access logging.

Apple M5 (10 cores), release build, 20,000 requests per target:

| Path | p50 | p90 | p99 | mean |
|---|---|---|---|---|
| direct to mock provider | 34.5 µs | 63.2 µs | 149.0 µs | 47.1 µs |
| gateway, routing only | 74.0 µs | 125.2 µs | 272.8 µs | 94.3 µs |
| gateway, all controls (rate limit, budget, redaction) | 75.3 µs | 128.3 µs | 268.0 µs | 98.0 µs |
| **added by gateway (all controls)** | **+40.8 µs** | **+65.1 µs** | **+118.9 µs** | **+50.9 µs** |

Throughput with 32 concurrent clients: about 64k req/s through the gateway (about 141k
req/s direct to the mock). The overhead is a second loopback hop plus about 40 µs of
processing, which is under 0.01% of a typical 0.5 to 5 s LLM call. (Access logging went to
a null sink in the benchmark. Writing to stdout adds some cost.)

## Tests

```bash
cargo test                                   # unit + integration, no network beyond localhost
cargo clippy --all-targets -- -D warnings
```

- **Unit tests (57)**: translation for each provider, SSE decoder, breaker state machine,
  backoff, weighted/latency ordering, token bucket, budget periods, cache keys, redaction
  (incl. Luhn check), error classification, config validation.
- **`tests/api.rs` (13)**: end-to-end through HTTP against wiremock providers: auth, model
  filtering, routing + cost + usage, streaming, Anthropic tool calls, cache, rate limit, PII
  redaction, validation, upstream 4xx passthrough, admin auth, hot reload.
- **`tests/providers.rs` (8)**: real Bedrock SDK against a mock endpoint (Converse,
  tool use, error-type classification, ConverseStream event-stream framing, mid-stream
  `throttlingException`), OpenAI and Anthropic error mapping.
- **`tests/scenarios.rs` (10)**: the provider-degradation scenario (below).
- **`tests/telemetry.rs` (1)**: GenAI span attributes via an in-memory OTel exporter.

Provider tests never call AWS or a real LLM API. Bedrock uses static dummy credentials and
a local `endpoint_url`.

## Scenarios covered

[`scenarios/llm/provider-degradation`](scenarios/llm/provider-degradation/scenario.yaml):
symptom *"the LLM is down / slow"*, four root causes. Each variant has offline fixtures
(`logs.jsonl` in the gateway's real access-log schema, `metrics.json`, `expected.json`) for
an SRE agent, and a live simulation in `tests/scenarios.rs` against mock providers:

| Variant | Simulated as | Gateway behaviour asserted |
|---|---|---|
| `bedrock-throttling` | Bedrock returns 429 `ThrottlingException` (also mid-stream) | retries with backoff, breaker opens after 3 failures and stops sending traffic, callers get 200 via Anthropic (`fallback=true`). If the fallback is also throttled: 503 `upstream_unavailable`, `source=upstream`, `Retry-After` |
| `latency-spike` | primary takes 1.5 s to the first token | fails over at `first_token_timeout_ms` with no client error, TTFT histogram shows it. Without a timeout only TTFT reveals it. `latency` strategy moves traffic to the faster target |
| `model-deprecated` | Bedrock 404 `ResourceNotFoundException` "end of its life" | no retry, fallback works, **breaker stays closed** (provider is healthy). Single-target route returns 502 `upstream_model_not_found` naming the model id |
| `budget-exhausted` | tiny hard budget, 150k-token prompts | soft-limit warning header, then 402 `budget_exceeded`, `source=budget`, no upstream call. Another key on the same providers still gets 200. Soft enforcement warns but never blocks |

A fixture test checks that every variant in `scenario.yaml` has fixtures, that the
access-log lines deserialize into the gateway's `AccessLogRecord`, and that each fixture
carries its distinguishing signature.

## Roadmap

Implemented as interfaces with in-memory implementations, or not yet done:

- **Redis backends** for `ResponseCache` and `UsageStore` (traits exist, in-memory only
  today). Rate limits and budgets are therefore per replica. Redis/`GCRA` is needed for
  exact limits across replicas.
- **Semantic cache** (embedding similarity) next to the exact-match cache. Streaming
  responses are not cached yet.
- **Multimodal content** (images, documents): text and tools only today.
- **Pricing nuances**: prompt-cache read/write tokens, Bedrock batch and provisioned
  throughput, long-context tiers. The table is flat per-model input/output today.
- **PII**: redaction only (no block mode); the regex rules are a baseline, not a DLP
  product. An NER-based hook would plug into `PromptHook`.
- **More providers**: Vertex AI, Azure OpenAI, Bedrock `InvokeModel` for non-Converse
  models. `/v1/embeddings` and `/v1/responses` endpoints.
- **Admin API for keys** (create/rotate/revoke) instead of config-only keys; OIDC/JWT
  auth for callers.
- **Helm chart** generated from `deploy/k8s`, plus Grafana dashboards and alert rules
  (TTFT p95, breaker open, budget soft limit).

## License

[MIT](LICENSE)
