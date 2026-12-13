//! Error taxonomy.
//!
//! Two layers:
//! * [`ProviderError`] — what went wrong talking to an upstream, classified into a
//!   [`ProviderErrorKind`] that drives retry / fallback / circuit-breaker decisions.
//! * [`GatewayError`] — what the *client* sees. Every variant has a stable `code`
//!   and an `error_source` (`gateway`, `rate_limit`, `budget`, `upstream`) so an
//!   app or an on-call engineer can tell "my team is out of budget" apart from
//!   "Bedrock is throttling" at a glance.

use std::fmt;
use std::time::Duration;

use axum::http::{HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use serde::Serialize;
use serde_json::json;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ProviderErrorKind {
    /// 429 / Bedrock `ThrottlingException` / `ServiceQuotaExceededException`.
    RateLimited,
    /// 503 / 529 / Bedrock `ServiceUnavailableException`, `ModelNotReadyException`.
    Overloaded,
    /// 500 / 502 / Bedrock `InternalServerException`, `ModelErrorException`.
    ServerError,
    /// Request or first-token deadline exceeded; Bedrock `ModelTimeoutException`.
    Timeout,
    /// TCP/TLS/DNS failure before a response arrived.
    Connection,
    /// The model id is unknown or retired on this provider (404, Bedrock validation).
    ModelNotFound,
    /// The request itself is invalid (400). Retrying elsewhere will not help.
    InvalidRequest,
    /// 401/403: the gateway's credentials for this provider are wrong.
    Authentication,
    /// Upstream answered with something we could not parse.
    Protocol,
    /// Synthetic: the provider's circuit breaker is open, no call was made.
    CircuitOpen,
}

impl ProviderErrorKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::RateLimited => "rate_limited",
            Self::Overloaded => "overloaded",
            Self::ServerError => "server_error",
            Self::Timeout => "timeout",
            Self::Connection => "connection",
            Self::ModelNotFound => "model_not_found",
            Self::InvalidRequest => "invalid_request",
            Self::Authentication => "authentication",
            Self::Protocol => "protocol",
            Self::CircuitOpen => "circuit_open",
        }
    }

    /// Worth retrying against the *same* provider after a backoff.
    pub fn is_retriable(self) -> bool {
        matches!(
            self,
            Self::RateLimited
                | Self::Overloaded
                | Self::ServerError
                | Self::Timeout
                | Self::Connection
        )
    }

    /// Worth trying the *next* target. Everything except a malformed request:
    /// a 400 would fail identically on every provider.
    pub fn allows_fallback(self) -> bool {
        !matches!(self, Self::InvalidRequest)
    }

    /// Signals provider health. A retired model id or a bad request says nothing
    /// about whether the provider is up, so they must not trip the breaker.
    pub fn counts_toward_breaker(self) -> bool {
        matches!(
            self,
            Self::RateLimited
                | Self::Overloaded
                | Self::ServerError
                | Self::Timeout
                | Self::Connection
                | Self::Protocol
        )
    }
}

impl fmt::Display for ProviderErrorKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Debug, Clone, thiserror::Error)]
#[error("{provider}: {kind}{}: {message}", status.map(|s| format!(" (HTTP {s})")).unwrap_or_default())]
pub struct ProviderError {
    pub kind: ProviderErrorKind,
    pub provider: String,
    pub status: Option<u16>,
    /// Provider-specific error code, e.g. `ThrottlingException`, `overloaded_error`.
    pub upstream_code: Option<String>,
    pub message: String,
    pub retry_after: Option<Duration>,
}

impl ProviderError {
    pub fn new(
        kind: ProviderErrorKind,
        provider: impl Into<String>,
        message: impl Into<String>,
    ) -> Self {
        Self {
            kind,
            provider: provider.into(),
            status: None,
            upstream_code: None,
            message: message.into(),
            retry_after: None,
        }
    }

    pub fn with_status(mut self, status: u16) -> Self {
        self.status = Some(status);
        self
    }

    pub fn with_code(mut self, code: impl Into<String>) -> Self {
        self.upstream_code = Some(code.into());
        self
    }

    pub fn with_retry_after(mut self, retry_after: Option<Duration>) -> Self {
        self.retry_after = retry_after;
        self
    }

    pub fn timeout(provider: impl Into<String>, what: &str, after: Duration) -> Self {
        Self::new(
            ProviderErrorKind::Timeout,
            provider,
            format!("{what} not received within {}ms", after.as_millis()),
        )
    }

    pub fn protocol(provider: impl Into<String>, message: impl Into<String>) -> Self {
        Self::new(ProviderErrorKind::Protocol, provider, message)
    }

    /// Classify a non-2xx HTTP response using status plus the provider's error
    /// code/message (shared by the OpenAI-compatible and Anthropic providers).
    pub fn from_http(
        provider: impl Into<String>,
        status: u16,
        code: Option<String>,
        message: String,
        retry_after: Option<Duration>,
    ) -> Self {
        let lower_code = code.as_deref().unwrap_or_default().to_ascii_lowercase();
        let lower_msg = message.to_ascii_lowercase();
        let model_missing = lower_code.contains("model_not_found")
            || lower_code.contains("not_found")
            || (lower_msg.contains("model")
                && (lower_msg.contains("not found")
                    || lower_msg.contains("does not exist")
                    || lower_msg.contains("deprecated")
                    || lower_msg.contains("retired")));
        let kind = match status {
            429 => ProviderErrorKind::RateLimited,
            503 | 529 => ProviderErrorKind::Overloaded,
            408 | 504 => ProviderErrorKind::Timeout,
            401 | 403 => ProviderErrorKind::Authentication,
            404 => ProviderErrorKind::ModelNotFound,
            400 | 422 if model_missing => ProviderErrorKind::ModelNotFound,
            400..=499 => ProviderErrorKind::InvalidRequest,
            500..=599 => ProviderErrorKind::ServerError,
            _ => ProviderErrorKind::Protocol,
        };
        let mut err = Self::new(kind, provider, message)
            .with_status(status)
            .with_retry_after(retry_after);
        err.upstream_code = code;
        err
    }
}

/// Parse a `Retry-After` header given in seconds (the form LLM APIs use).
pub fn parse_retry_after(headers: &reqwest::header::HeaderMap) -> Option<Duration> {
    let raw = headers.get(reqwest::header::RETRY_AFTER)?.to_str().ok()?;
    raw.trim()
        .parse::<f64>()
        .ok()
        .filter(|s| *s >= 0.0)
        .map(Duration::from_secs_f64)
}

/// Compact summary of one upstream attempt, embedded in client errors and access logs.
#[derive(Debug, Clone, PartialEq, Serialize, serde::Deserialize)]
pub struct AttemptSummary {
    pub provider: String,
    pub model: String,
    /// `success` or a [`ProviderErrorKind`] string.
    pub outcome: String,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub status: Option<u16>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub upstream_code: Option<String>,
    pub latency_ms: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum LimitKind {
    Requests,
    Tokens,
}

impl LimitKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Requests => "requests",
            Self::Tokens => "tokens",
        }
    }
}

/// Client-facing error. Rendered in the OpenAI error envelope with extra fields.
#[derive(Debug, Clone, thiserror::Error)]
pub enum GatewayError {
    #[error("Missing or invalid API key. Send 'Authorization: Bearer <virtual key>'.")]
    Unauthorized,

    #[error("Admin endpoints are disabled or the admin token is invalid.")]
    AdminForbidden,

    #[error(
        "The model '{model}' does not exist on this gateway. Call GET /v1/models for the list."
    )]
    ModelNotFound { model: String },

    #[error("Key '{key}' is not allowed to use model '{model}'.")]
    ModelNotAllowed { model: String, key: String },

    #[error("{0}")]
    InvalidRequest(String),

    #[error(
        "Gateway rate limit exceeded for key '{key}' ({} per minute). Retry after {}s. This is a gateway quota, not a provider outage.",
        limit.as_str(), retry_after.as_secs().max(1)
    )]
    RateLimited {
        key: String,
        limit: LimitKind,
        retry_after: Duration,
    },

    #[error(
        "Monthly budget exhausted for key '{key}': spent ${spent_usd:.4} of ${budget_usd:.2}. Resets at {resets_at}. This is a spend limit set by your platform team, not a provider outage."
    )]
    BudgetExceeded {
        key: String,
        spent_usd: f64,
        budget_usd: f64,
        resets_at: String,
    },

    #[error(
        "All upstream providers for model '{alias}' are unavailable: {}",
        summarize(attempts)
    )]
    UpstreamUnavailable {
        alias: String,
        attempts: Vec<AttemptSummary>,
        retry_after: Option<Duration>,
    },

    #[error(
        "Upstream providers for model '{alias}' timed out: {}",
        summarize(attempts)
    )]
    UpstreamTimeout {
        alias: String,
        attempts: Vec<AttemptSummary>,
    },

    #[error(
        "No provider could serve model '{alias}': the configured upstream model ids were not found (retired or deprecated?): {}",
        summarize(attempts)
    )]
    UpstreamModelNotFound {
        alias: String,
        attempts: Vec<AttemptSummary>,
    },

    #[error("The upstream provider '{provider}' rejected the request: {message}")]
    UpstreamRejected {
        provider: String,
        status: u16,
        message: String,
    },

    #[error("Internal gateway error: {0}")]
    Internal(String),
}

fn summarize(attempts: &[AttemptSummary]) -> String {
    if attempts.is_empty() {
        return "no attempts were made".into();
    }
    attempts
        .iter()
        .map(|a| {
            let code = a
                .upstream_code
                .as_deref()
                .map(|c| format!(" ({c})"))
                .unwrap_or_default();
            format!("{}/{} -> {}{}", a.provider, a.model, a.outcome, code)
        })
        .collect::<Vec<_>>()
        .join("; ")
}

impl GatewayError {
    pub fn status(&self) -> StatusCode {
        match self {
            Self::Unauthorized => StatusCode::UNAUTHORIZED,
            Self::AdminForbidden | Self::ModelNotAllowed { .. } => StatusCode::FORBIDDEN,
            Self::ModelNotFound { .. } => StatusCode::NOT_FOUND,
            Self::InvalidRequest(_) => StatusCode::BAD_REQUEST,
            Self::RateLimited { .. } => StatusCode::TOO_MANY_REQUESTS,
            Self::BudgetExceeded { .. } => StatusCode::PAYMENT_REQUIRED,
            Self::UpstreamUnavailable { .. } => StatusCode::SERVICE_UNAVAILABLE,
            Self::UpstreamTimeout { .. } => StatusCode::GATEWAY_TIMEOUT,
            Self::UpstreamModelNotFound { .. } => StatusCode::BAD_GATEWAY,
            Self::UpstreamRejected { status, .. } => {
                StatusCode::from_u16(*status).unwrap_or(StatusCode::BAD_REQUEST)
            }
            Self::Internal(_) => StatusCode::INTERNAL_SERVER_ERROR,
        }
    }

    /// Stable machine-readable code (`error.code`).
    pub fn code(&self) -> &'static str {
        match self {
            Self::Unauthorized => "invalid_api_key",
            Self::AdminForbidden => "admin_forbidden",
            Self::ModelNotFound { .. } => "model_not_found",
            Self::ModelNotAllowed { .. } => "model_not_allowed",
            Self::InvalidRequest(_) => "invalid_request",
            Self::RateLimited { .. } => "rate_limit_exceeded",
            Self::BudgetExceeded { .. } => "budget_exceeded",
            Self::UpstreamUnavailable { .. } => "upstream_unavailable",
            Self::UpstreamTimeout { .. } => "upstream_timeout",
            Self::UpstreamModelNotFound { .. } => "upstream_model_not_found",
            Self::UpstreamRejected { .. } => "upstream_rejected_request",
            Self::Internal(_) => "internal_error",
        }
    }

    /// OpenAI-style `error.type`.
    pub fn error_type(&self) -> &'static str {
        match self {
            Self::Unauthorized => "authentication_error",
            Self::AdminForbidden | Self::ModelNotAllowed { .. } => "permission_error",
            Self::ModelNotFound { .. }
            | Self::InvalidRequest(_)
            | Self::UpstreamRejected { .. } => "invalid_request_error",
            Self::RateLimited { .. } => "rate_limit_error",
            Self::BudgetExceeded { .. } => "insufficient_quota",
            Self::UpstreamUnavailable { .. }
            | Self::UpstreamTimeout { .. }
            | Self::UpstreamModelNotFound { .. } => "upstream_error",
            Self::Internal(_) => "server_error",
        }
    }

    /// Who is responsible: the caller/gateway config, a quota, a budget, or the upstream.
    pub fn error_source(&self) -> &'static str {
        match self {
            Self::RateLimited { .. } => "rate_limit",
            Self::BudgetExceeded { .. } => "budget",
            Self::UpstreamUnavailable { .. }
            | Self::UpstreamTimeout { .. }
            | Self::UpstreamModelNotFound { .. }
            | Self::UpstreamRejected { .. } => "upstream",
            _ => "gateway",
        }
    }

    pub fn retry_after(&self) -> Option<Duration> {
        match self {
            Self::RateLimited { retry_after, .. } => Some(*retry_after),
            Self::UpstreamUnavailable { retry_after, .. } => *retry_after,
            _ => None,
        }
    }

    pub fn attempts(&self) -> &[AttemptSummary] {
        match self {
            Self::UpstreamUnavailable { attempts, .. }
            | Self::UpstreamTimeout { attempts, .. }
            | Self::UpstreamModelNotFound { attempts, .. } => attempts,
            _ => &[],
        }
    }

    /// JSON body in the OpenAI error envelope, extended with gateway fields.
    pub fn body(&self) -> serde_json::Value {
        let mut error = json!({
            "message": self.to_string(),
            "type": self.error_type(),
            "code": self.code(),
            "param": null,
            "source": self.error_source(),
        });
        if !self.attempts().is_empty() {
            error["attempts"] = json!(self.attempts());
        }
        if let Self::BudgetExceeded {
            spent_usd,
            budget_usd,
            resets_at,
            ..
        } = self
        {
            error["budget"] = json!({
                "spent_usd": spent_usd,
                "limit_usd": budget_usd,
                "resets_at": resets_at,
            });
        }
        json!({ "error": error })
    }
}

pub const ERROR_SOURCE_HEADER: &str = "x-llm-gateway-error-source";

impl IntoResponse for GatewayError {
    fn into_response(self) -> Response {
        let mut resp = (self.status(), axum::Json(self.body())).into_response();
        let headers = resp.headers_mut();
        headers.insert(
            ERROR_SOURCE_HEADER,
            HeaderValue::from_static(self.error_source()),
        );
        if let Some(retry) = self.retry_after() {
            let secs = retry.as_secs_f64().ceil().max(1.0) as u64;
            if let Ok(v) = HeaderValue::from_str(&secs.to_string()) {
                headers.insert(header::RETRY_AFTER, v);
            }
        }
        resp
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn http_classification() {
        let c = |status, code: Option<&str>, msg: &str| {
            ProviderError::from_http("p", status, code.map(String::from), msg.into(), None).kind
        };
        assert_eq!(c(429, None, "slow down"), ProviderErrorKind::RateLimited);
        assert_eq!(
            c(529, Some("overloaded_error"), "x"),
            ProviderErrorKind::Overloaded
        );
        assert_eq!(c(500, None, "boom"), ProviderErrorKind::ServerError);
        assert_eq!(
            c(404, Some("model_not_found"), "x"),
            ProviderErrorKind::ModelNotFound
        );
        assert_eq!(
            c(400, None, "The model `gpt-3` does not exist"),
            ProviderErrorKind::ModelNotFound
        );
        assert_eq!(
            c(400, None, "messages: required"),
            ProviderErrorKind::InvalidRequest
        );
        assert_eq!(c(401, None, "bad key"), ProviderErrorKind::Authentication);
    }

    #[test]
    fn kind_policies() {
        use ProviderErrorKind::*;
        assert!(RateLimited.is_retriable() && RateLimited.counts_toward_breaker());
        assert!(!ModelNotFound.is_retriable() && !ModelNotFound.counts_toward_breaker());
        assert!(ModelNotFound.allows_fallback());
        assert!(!InvalidRequest.allows_fallback());
        assert!(!CircuitOpen.counts_toward_breaker());
    }

    #[test]
    fn budget_error_is_distinguishable_from_outage() {
        let budget = GatewayError::BudgetExceeded {
            key: "team-a".into(),
            spent_usd: 10.0,
            budget_usd: 10.0,
            resets_at: "2027-01-01T00:00:00Z".into(),
        };
        let outage = GatewayError::UpstreamUnavailable {
            alias: "smart".into(),
            attempts: vec![],
            retry_after: None,
        };
        assert_eq!(budget.status(), StatusCode::PAYMENT_REQUIRED);
        assert_eq!(budget.error_source(), "budget");
        assert_eq!(outage.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(outage.error_source(), "upstream");
        assert!(budget.to_string().contains("not a provider outage"));
        assert_eq!(budget.body()["error"]["budget"]["limit_usd"], 10.0);
    }
}
