//! Gateway configuration (TOML), validation and defaults.
//!
//! The config is the single source of truth for providers, model aliases,
//! virtual keys, pricing and controls. It is hot-reloadable: see [`crate::reload`].

use std::collections::{BTreeMap, HashSet};
use std::net::SocketAddr;
use std::path::Path;
use std::time::Duration;

use anyhow::{Context, bail, ensure};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    #[serde(default)]
    pub server: ServerConfig,
    #[serde(default)]
    pub telemetry: TelemetryConfig,
    /// Global retry defaults; providers may override `max_retries`.
    #[serde(default)]
    pub retry: RetryConfig,
    pub providers: BTreeMap<String, ProviderConfig>,
    /// Model aliases exposed to clients (`fast`, `smart`, ...).
    pub models: Vec<ModelRoute>,
    /// Price per million tokens, keyed by *provider model id*.
    #[serde(default)]
    pub pricing: BTreeMap<String, Price>,
    #[serde(default)]
    pub keys: Vec<VirtualKeyConfig>,
    #[serde(default)]
    pub cache: CacheConfig,
    #[serde(default)]
    pub redaction: RedactionConfig,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ServerConfig {
    #[serde(default = "default_listen")]
    pub listen: SocketAddr,
    /// End-to-end deadline for one client request, across all retries/fallbacks.
    #[serde(default = "default_request_timeout_ms")]
    pub request_timeout_ms: u64,
    /// Environment variable holding the admin bearer token (recommended).
    pub admin_token_env: Option<String>,
    /// Inline admin token. Development only; prefer `admin_token_env`.
    pub admin_token: Option<String>,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            listen: default_listen(),
            request_timeout_ms: default_request_timeout_ms(),
            admin_token_env: None,
            admin_token: None,
        }
    }
}

impl ServerConfig {
    pub fn request_timeout(&self) -> Duration {
        Duration::from_millis(self.request_timeout_ms)
    }

    /// Resolved admin token; `None` disables admin endpoints.
    pub fn resolve_admin_token(&self) -> Option<String> {
        self.admin_token_env
            .as_deref()
            .and_then(|var| std::env::var(var).ok())
            .or_else(|| self.admin_token.clone())
            .filter(|t| !t.is_empty())
    }
}

fn default_listen() -> SocketAddr {
    SocketAddr::from(([0, 0, 0, 0], 8080))
}

fn default_request_timeout_ms() -> u64 {
    120_000
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LogFormat {
    #[default]
    Json,
    Pretty,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TelemetryConfig {
    #[serde(default)]
    pub log_format: LogFormat,
    /// `RUST_LOG`-style filter; the `RUST_LOG` env var wins if set.
    #[serde(default = "default_log_level")]
    pub log_level: String,
    /// OTLP/HTTP endpoint, e.g. `http://otel-collector:4318`. Tracing export is off when unset.
    pub otlp_endpoint: Option<String>,
    #[serde(default = "default_service_name")]
    pub service_name: String,
    /// Emit one structured JSON access-log line per request to stdout.
    #[serde(default = "default_true")]
    pub access_log: bool,
}

impl Default for TelemetryConfig {
    fn default() -> Self {
        Self {
            log_format: LogFormat::Json,
            log_level: default_log_level(),
            otlp_endpoint: None,
            service_name: default_service_name(),
            access_log: true,
        }
    }
}

fn default_log_level() -> String {
    "info".into()
}

fn default_service_name() -> String {
    "llm-gateway".into()
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RetryConfig {
    #[serde(default = "default_max_retries")]
    pub max_retries: u32,
    #[serde(default = "default_base_backoff_ms")]
    pub base_backoff_ms: u64,
    #[serde(default = "default_max_backoff_ms")]
    pub max_backoff_ms: u64,
}

impl Default for RetryConfig {
    fn default() -> Self {
        Self {
            max_retries: default_max_retries(),
            base_backoff_ms: default_base_backoff_ms(),
            max_backoff_ms: default_max_backoff_ms(),
        }
    }
}

fn default_max_retries() -> u32 {
    2
}

fn default_base_backoff_ms() -> u64 {
    100
}

fn default_max_backoff_ms() -> u64 {
    2_000
}

#[derive(Debug, Clone, Deserialize)]
pub struct ProviderConfig {
    #[serde(flatten)]
    pub kind: ProviderKind,
    /// Deadline for one non-streaming attempt.
    #[serde(default = "default_provider_timeout_ms")]
    pub timeout_ms: u64,
    /// Deadline for the first streamed token. Defaults to `timeout_ms`.
    pub first_token_timeout_ms: Option<u64>,
    /// Override of `retry.max_retries` for this provider.
    pub max_retries: Option<u32>,
    #[serde(default)]
    pub breaker: BreakerConfig,
}

impl ProviderConfig {
    pub fn timeout(&self) -> Duration {
        Duration::from_millis(self.timeout_ms)
    }

    pub fn first_token_timeout(&self) -> Duration {
        Duration::from_millis(self.first_token_timeout_ms.unwrap_or(self.timeout_ms))
    }
}

fn default_provider_timeout_ms() -> u64 {
    60_000
}

/// Provider type plus type-specific settings (`kind = "openai" | "anthropic" | "bedrock"`).
#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ProviderKind {
    /// Any OpenAI-compatible Chat Completions endpoint: OpenAI, vLLM, Ollama, LM Studio, ...
    Openai {
        /// Base URL including the version prefix, e.g. `https://api.openai.com/v1`.
        base_url: String,
        api_key_env: Option<String>,
        /// Inline key. Development only.
        api_key: Option<String>,
        #[serde(default)]
        headers: BTreeMap<String, String>,
    },
    /// Anthropic Messages API.
    Anthropic {
        #[serde(default = "default_anthropic_base_url")]
        base_url: String,
        api_key_env: Option<String>,
        api_key: Option<String>,
        /// `anthropic-version` header. With `2026-10-21` or later, sampling params are dropped.
        #[serde(default = "default_anthropic_version")]
        api_version: String,
        /// Anthropic requires `max_tokens`; used when the client omits it.
        #[serde(default = "default_anthropic_max_tokens")]
        default_max_tokens: u32,
    },
    /// Amazon Bedrock Converse / ConverseStream. Credentials come from the
    /// standard AWS chain (IRSA / EKS Pod Identity / env / profile).
    Bedrock {
        region: Option<String>,
        /// e.g. a VPC interface endpoint.
        endpoint_url: Option<String>,
        profile: Option<String>,
    },
}

impl ProviderKind {
    pub fn kind_name(&self) -> &'static str {
        match self {
            Self::Openai { .. } => "openai",
            Self::Anthropic { .. } => "anthropic",
            Self::Bedrock { .. } => "bedrock",
        }
    }
}

fn default_anthropic_base_url() -> String {
    "https://api.anthropic.com".into()
}

fn default_anthropic_version() -> String {
    "2023-06-01".into()
}

fn default_anthropic_max_tokens() -> u32 {
    4096
}

/// Resolve an API key from an env var name or an inline value.
pub fn resolve_secret(env: Option<&str>, inline: Option<&str>) -> Option<String> {
    env.and_then(|var| std::env::var(var).ok())
        .or_else(|| inline.map(str::to_owned))
        .filter(|k| !k.is_empty())
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BreakerConfig {
    /// Consecutive health failures that open the circuit.
    #[serde(default = "default_failure_threshold")]
    pub failure_threshold: u32,
    /// How long the circuit stays open before a half-open probe.
    #[serde(default = "default_open_ms")]
    pub open_ms: u64,
    /// Concurrent probes allowed while half-open.
    #[serde(default = "default_half_open_max")]
    pub half_open_max_requests: u32,
}

impl Default for BreakerConfig {
    fn default() -> Self {
        Self {
            failure_threshold: default_failure_threshold(),
            open_ms: default_open_ms(),
            half_open_max_requests: default_half_open_max(),
        }
    }
}

fn default_failure_threshold() -> u32 {
    5
}

fn default_open_ms() -> u64 {
    30_000
}

fn default_half_open_max() -> u32 {
    1
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Strategy {
    /// Try targets in the listed order (primary + fallbacks).
    #[default]
    Ordered,
    /// Weighted random primary, remaining targets as fallbacks.
    Weighted,
    /// Lowest observed latency (EWMA) first; unmeasured targets are explored first.
    Latency,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelRoute {
    pub alias: String,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub strategy: Strategy,
    pub targets: Vec<Target>,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Target {
    pub provider: String,
    /// Provider-specific model id (e.g. a Bedrock inference profile id).
    pub model: String,
    #[serde(default = "default_weight")]
    pub weight: u32,
}

fn default_weight() -> u32 {
    1
}

#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Price {
    pub input_per_mtok: f64,
    pub output_per_mtok: f64,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VirtualKeyConfig {
    /// Human-readable identity used in metrics, logs and usage reports.
    pub name: String,
    /// Plaintext key. Development only; prefer `key_sha256`.
    pub key: Option<String>,
    /// Hex SHA-256 of the key (`llm-gateway hash-key <key>`).
    pub key_sha256: Option<String>,
    pub team: Option<String>,
    /// Aliases this key may use; empty means all.
    #[serde(default)]
    pub allowed_models: Vec<String>,
    pub rate_limit: Option<RateLimitConfig>,
    pub budget: Option<BudgetConfig>,
}

#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RateLimitConfig {
    pub requests_per_minute: Option<u32>,
    pub tokens_per_minute: Option<u32>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum BudgetEnforcement {
    /// Reject requests once the budget is spent (HTTP 402).
    #[default]
    Hard,
    /// Never reject; flag responses and metrics only.
    Soft,
}

#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BudgetConfig {
    pub monthly_usd: f64,
    /// Percentage of the budget after which responses carry a warning header.
    #[serde(default = "default_soft_limit_pct")]
    pub soft_limit_pct: f64,
    #[serde(default)]
    pub enforcement: BudgetEnforcement,
}

fn default_soft_limit_pct() -> f64 {
    80.0
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CacheScope {
    /// Entries are only shared between requests of the same virtual key.
    #[default]
    PerKey,
    /// Entries are shared across keys (only for non-sensitive workloads).
    Global,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CacheConfig {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default = "default_cache_ttl")]
    pub ttl_secs: u64,
    #[serde(default = "default_cache_entries")]
    pub max_entries: usize,
    #[serde(default)]
    pub scope: CacheScope,
}

impl Default for CacheConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            ttl_secs: default_cache_ttl(),
            max_entries: default_cache_entries(),
            scope: CacheScope::PerKey,
        }
    }
}

fn default_cache_ttl() -> u64 {
    300
}

fn default_cache_entries() -> usize {
    10_000
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RedactionConfig {
    #[serde(default)]
    pub enabled: bool,
    /// Built-in detectors to enable. See [`crate::controls::redact::BUILTIN_RULES`].
    #[serde(default = "default_builtin_rules")]
    pub builtin: Vec<String>,
    #[serde(default)]
    pub custom: Vec<CustomRedactionRule>,
}

impl Default for RedactionConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            builtin: default_builtin_rules(),
            custom: Vec::new(),
        }
    }
}

fn default_builtin_rules() -> Vec<String> {
    crate::controls::redact::BUILTIN_RULES
        .iter()
        .map(|s| (*s).to_owned())
        .collect()
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CustomRedactionRule {
    pub name: String,
    pub pattern: String,
    pub replacement: String,
}

impl Config {
    pub fn from_toml_str(raw: &str) -> anyhow::Result<Self> {
        let cfg: Config = toml::from_str(raw).context("parsing gateway config")?;
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn load(path: &Path) -> anyhow::Result<Self> {
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("reading config file {}", path.display()))?;
        Self::from_toml_str(&raw).with_context(|| format!("in {}", path.display()))
    }

    /// Semantic validation beyond what serde enforces.
    pub fn validate(&self) -> anyhow::Result<()> {
        ensure!(
            !self.providers.is_empty(),
            "at least one provider is required"
        );
        for (name, p) in &self.providers {
            ensure!(
                p.timeout_ms > 0,
                "provider '{name}': timeout_ms must be > 0"
            );
            ensure!(
                p.breaker.failure_threshold > 0,
                "provider '{name}': breaker.failure_threshold must be > 0"
            );
            if let ProviderKind::Openai { base_url, .. }
            | ProviderKind::Anthropic { base_url, .. } = &p.kind
            {
                ensure!(
                    base_url.starts_with("http://") || base_url.starts_with("https://"),
                    "provider '{name}': base_url must be http(s)"
                );
            }
        }

        let mut aliases = HashSet::new();
        for route in &self.models {
            ensure!(
                aliases.insert(route.alias.as_str()),
                "duplicate model alias '{}'",
                route.alias
            );
            ensure!(
                !route.targets.is_empty(),
                "model '{}' has no targets",
                route.alias
            );
            for t in &route.targets {
                ensure!(
                    self.providers.contains_key(&t.provider),
                    "model '{}' references unknown provider '{}'",
                    route.alias,
                    t.provider
                );
            }
            if route.strategy == Strategy::Weighted {
                ensure!(
                    route.targets.iter().any(|t| t.weight > 0),
                    "model '{}': weighted strategy needs at least one non-zero weight",
                    route.alias
                );
            }
        }

        for (model, price) in &self.pricing {
            ensure!(
                price.input_per_mtok >= 0.0 && price.output_per_mtok >= 0.0,
                "pricing for '{model}' must be non-negative"
            );
        }

        let mut names = HashSet::new();
        for key in &self.keys {
            ensure!(
                names.insert(key.name.as_str()),
                "duplicate key name '{}'",
                key.name
            );
            match (&key.key, &key.key_sha256) {
                (Some(_), None) => {}
                (None, Some(h)) => ensure!(
                    h.len() == 64 && h.chars().all(|c| c.is_ascii_hexdigit()),
                    "key '{}': key_sha256 must be 64 hex chars",
                    key.name
                ),
                _ => bail!(
                    "key '{}': set exactly one of `key` or `key_sha256`",
                    key.name
                ),
            }
            for alias in &key.allowed_models {
                ensure!(
                    aliases.contains(alias.as_str()),
                    "key '{}' allows unknown model '{alias}'",
                    key.name
                );
            }
            if let Some(b) = key.budget {
                ensure!(
                    b.monthly_usd >= 0.0,
                    "key '{}': budget must be >= 0",
                    key.name
                );
                ensure!(
                    (0.0..=100.0).contains(&b.soft_limit_pct),
                    "key '{}': soft_limit_pct must be within 0..=100",
                    key.name
                );
            }
        }

        if self.cache.enabled {
            ensure!(self.cache.max_entries > 0, "cache.max_entries must be > 0");
        }
        for rule in &self.redaction.builtin {
            ensure!(
                crate::controls::redact::BUILTIN_RULES.contains(&rule.as_str()),
                "unknown builtin redaction rule '{rule}'"
            );
        }
        for rule in &self.redaction.custom {
            regex::Regex::new(&rule.pattern)
                .with_context(|| format!("redaction rule '{}' has an invalid regex", rule.name))?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MINIMAL: &str = r#"
        [providers.local]
        kind = "openai"
        base_url = "http://localhost:11434/v1"

        [[models]]
        alias = "fast"
        targets = [{ provider = "local", model = "llama3.2" }]

        [[keys]]
        name = "dev"
        key = "sk-dev"
    "#;

    #[test]
    fn parses_minimal_config_with_defaults() {
        let cfg = Config::from_toml_str(MINIMAL).unwrap();
        assert_eq!(cfg.server.listen.port(), 8080);
        assert_eq!(cfg.retry.max_retries, 2);
        let p = &cfg.providers["local"];
        assert_eq!(p.breaker.failure_threshold, 5);
        assert_eq!(p.first_token_timeout(), p.timeout());
        assert_eq!(cfg.models[0].strategy, Strategy::Ordered);
    }

    #[test]
    fn rejects_unknown_provider_reference() {
        let bad = MINIMAL.replace("provider = \"local\"", "provider = \"nope\"");
        let err = Config::from_toml_str(&bad).unwrap_err();
        assert!(format!("{err:#}").contains("unknown provider 'nope'"));
    }

    #[test]
    fn rejects_key_with_both_forms() {
        let bad = format!("{MINIMAL}\nkey_sha256 = \"{}\"", "a".repeat(64));
        assert!(Config::from_toml_str(&bad).is_err());
    }

    #[test]
    fn rejects_unknown_fields() {
        let bad = format!("{MINIMAL}\n[cache]\nenabeld = true\n");
        assert!(Config::from_toml_str(&bad).is_err());
    }

    #[test]
    fn example_config_is_valid() {
        let raw = include_str!("../config/example.toml");
        Config::from_toml_str(raw).unwrap();
    }
}
