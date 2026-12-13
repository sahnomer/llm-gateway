//! # llm-gateway
//!
//! An OpenAI-compatible gateway in front of LLM providers (Amazon Bedrock,
//! Anthropic, any OpenAI-compatible server). Apps get one API; the platform
//! team gets routing with fallback, circuit breaking, rate limits, budgets,
//! caching, PII redaction, cost accounting and GenAI-semconv telemetry.
//!
//! Module map:
//! * [`api`] — axum HTTP layer
//! * [`gateway`] — the request pipeline
//! * [`routing`] — retries, backoff, breakers, fallback, strategies
//! * [`providers`] — provider trait + Bedrock / Anthropic / OpenAI-compatible
//! * [`controls`] — rate limits, budgets, cache, prompt hooks
//! * [`telemetry`] — metrics, tracing, access logs
//! * [`config`], [`reload`], [`state`] — configuration and hot reload

pub mod api;
pub mod canonical;
pub mod config;
pub mod controls;
pub mod cost;
pub mod error;
pub mod gateway;
pub mod providers;
pub mod reload;
pub mod routing;
pub mod state;
pub mod telemetry;
pub mod wire;

pub use config::Config;
pub use state::AppState;

/// Serve the gateway on an already-bound listener until `shutdown` resolves.
pub async fn serve(
    listener: tokio::net::TcpListener,
    state: AppState,
    shutdown: impl std::future::Future<Output = ()> + Send + 'static,
) -> std::io::Result<()> {
    axum::serve(listener, api::router(state))
        .with_graceful_shutdown(shutdown)
        .await
}
