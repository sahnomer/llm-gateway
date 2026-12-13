//! Upstream model providers.
//!
//! A provider translates the canonical request into its native API and back.
//! It does *not* retry, time out or fall back: those are routing concerns owned
//! by [`crate::routing`], so every provider gets identical reliability semantics.

pub mod anthropic;
#[cfg(feature = "bedrock")]
pub mod bedrock;
pub mod openai_compat;
pub mod sse;

use std::sync::Arc;
use std::time::Duration;

use anyhow::Context;
use async_trait::async_trait;

use crate::canonical::{ChatRequest, ChatResponse, ChatStream};
use crate::config::{ProviderConfig, ProviderKind, resolve_secret};
use crate::error::ProviderError;

#[async_trait]
pub trait Provider: Send + Sync + 'static {
    /// Instance name from config (e.g. `bedrock-us-east-1`).
    fn name(&self) -> &str;

    /// OpenTelemetry `gen_ai.system` value (`openai`, `anthropic`, `aws.bedrock`).
    fn system(&self) -> &'static str;

    /// Non-streaming completion against provider model id `model`.
    async fn chat(&self, model: &str, req: &ChatRequest) -> Result<ChatResponse, ProviderError>;

    /// Streaming completion. Resolves once the upstream accepted the request
    /// (HTTP status known); events then flow through the returned stream.
    async fn chat_stream(
        &self,
        model: &str,
        req: &ChatRequest,
    ) -> Result<ChatStream, ProviderError>;
}

pub type DynProvider = Arc<dyn Provider>;

/// Builds provider instances from config. Injected so tests (and future
/// plugin mechanisms) can supply custom providers or pre-configured clients.
#[async_trait]
pub trait ProviderFactory: Send + Sync {
    async fn build(&self, name: &str, cfg: &ProviderConfig) -> anyhow::Result<DynProvider>;
}

/// Shared HTTP client tuned for long-lived upstream connections.
pub fn default_http_client() -> reqwest::Client {
    reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(5))
        .pool_idle_timeout(Duration::from_secs(90))
        .tcp_nodelay(true)
        .user_agent(concat!("llm-gateway/", env!("CARGO_PKG_VERSION")))
        .build()
        .expect("static reqwest client configuration is valid")
}

pub struct DefaultProviderFactory {
    http: reqwest::Client,
}

impl DefaultProviderFactory {
    pub fn new(http: reqwest::Client) -> Self {
        Self { http }
    }
}

impl Default for DefaultProviderFactory {
    fn default() -> Self {
        Self::new(default_http_client())
    }
}

#[async_trait]
impl ProviderFactory for DefaultProviderFactory {
    async fn build(&self, name: &str, cfg: &ProviderConfig) -> anyhow::Result<DynProvider> {
        Ok(match &cfg.kind {
            ProviderKind::Openai {
                base_url,
                api_key_env,
                api_key,
                headers,
            } => Arc::new(
                openai_compat::OpenAiCompatProvider::new(
                    name,
                    base_url,
                    resolve_secret(api_key_env.as_deref(), api_key.as_deref()),
                    headers,
                    self.http.clone(),
                )
                .with_context(|| format!("provider '{name}'"))?,
            ),
            ProviderKind::Anthropic {
                base_url,
                api_key_env,
                api_key,
                api_version,
                default_max_tokens,
            } => Arc::new(anthropic::AnthropicProvider::new(
                name,
                base_url,
                resolve_secret(api_key_env.as_deref(), api_key.as_deref()),
                api_version,
                *default_max_tokens,
                self.http.clone(),
            )),
            #[cfg(feature = "bedrock")]
            ProviderKind::Bedrock {
                region,
                endpoint_url,
                profile,
            } => Arc::new(
                bedrock::BedrockProvider::from_env(
                    name,
                    region.clone(),
                    endpoint_url.clone(),
                    profile.clone(),
                )
                .await,
            ),
            #[cfg(not(feature = "bedrock"))]
            ProviderKind::Bedrock { .. } => {
                anyhow::bail!("provider '{name}': built without the `bedrock` feature")
            }
        })
    }
}

/// Read an error body as text, capped so a misbehaving upstream cannot
/// make us buffer megabytes into a log line.
pub(crate) async fn read_error_body(resp: reqwest::Response) -> String {
    const MAX: usize = 4096;
    match resp.text().await {
        Ok(mut t) => {
            if t.len() > MAX {
                let mut cut = MAX;
                while !t.is_char_boundary(cut) {
                    cut -= 1;
                }
                t.truncate(cut);
            }
            t
        }
        Err(e) => format!("<unreadable body: {e}>"),
    }
}

/// Map a reqwest transport error to a provider error.
pub(crate) fn transport_error(provider: &str, err: &reqwest::Error) -> ProviderError {
    use crate::error::ProviderErrorKind;
    let kind = if err.is_timeout() {
        ProviderErrorKind::Timeout
    } else {
        ProviderErrorKind::Connection
    };
    ProviderError::new(kind, provider, err.to_string())
}
