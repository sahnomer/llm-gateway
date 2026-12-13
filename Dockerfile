# syntax=docker/dockerfile:1.7
# Multi-stage build: static-ish Rust binary on a distroless, non-root runtime.

FROM rust:1-slim-bookworm AS builder
RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential cmake pkg-config \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY . .
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/src/target \
    cargo build --release --locked --bin llm-gateway \
 && install -Dm755 target/release/llm-gateway /out/llm-gateway

FROM gcr.io/distroless/cc-debian12:nonroot
LABEL org.opencontainers.image.title="llm-gateway" \
      org.opencontainers.image.description="OpenAI-compatible LLM gateway: routing, fallback, budgets, GenAI observability" \
      org.opencontainers.image.licenses="Apache-2.0"
COPY --from=builder /out/llm-gateway /usr/local/bin/llm-gateway
COPY config/example.toml /etc/llm-gateway/gateway.toml
ENV LLM_GATEWAY_CONFIG=/etc/llm-gateway/gateway.toml
EXPOSE 8080
USER nonroot:nonroot
ENTRYPOINT ["/usr/local/bin/llm-gateway"]
CMD ["serve"]
