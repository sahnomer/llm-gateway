//! Routing: resolve a model alias to ordered provider targets and execute an
//! operation against them with retries, jittered backoff, per-attempt
//! timeouts, circuit breaking and fallback.

pub mod breaker;
pub mod strategy;

use std::collections::HashMap;
use std::future::Future;
use std::time::Duration;

use tokio::time::Instant;
use tracing::{Instrument, Span, field};

use self::breaker::{Admission, BreakerRegistry, CircuitBreaker, Transition};
use self::strategy::{LatencyTracker, backoff_delay, order_targets};
use crate::canonical::ChatResponse;
use crate::config::{BreakerConfig, ModelRoute, ProviderConfig, RetryConfig, Target};
use crate::error::{AttemptSummary, GatewayError, ProviderError, ProviderErrorKind};
use crate::providers::DynProvider;
use crate::telemetry::genai;
use crate::telemetry::metrics::Metrics;

/// Effective reliability settings for one provider.
#[derive(Debug, Clone)]
pub struct ProviderSettings {
    pub timeout: Duration,
    pub first_token_timeout: Duration,
    pub max_retries: u32,
    pub base_backoff: Duration,
    pub max_backoff: Duration,
    pub breaker: BreakerConfig,
}

impl ProviderSettings {
    pub fn from_config(cfg: &ProviderConfig, retry: &RetryConfig) -> Self {
        Self {
            timeout: cfg.timeout(),
            first_token_timeout: cfg.first_token_timeout(),
            max_retries: cfg.max_retries.unwrap_or(retry.max_retries),
            base_backoff: Duration::from_millis(retry.base_backoff_ms),
            max_backoff: Duration::from_millis(retry.max_backoff_ms),
            breaker: cfg.breaker.clone(),
        }
    }
}

pub struct ProviderEntry {
    pub provider: DynProvider,
    pub settings: ProviderSettings,
}

/// Which deadline applies to an attempt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttemptMode {
    /// Whole response within `timeout`.
    Unary,
    /// First token within `first_token_timeout`.
    Stream,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedTarget {
    pub provider: String,
    /// `gen_ai.system` of the provider.
    pub system: &'static str,
    pub model: String,
}

#[derive(Debug)]
pub struct Routed<T> {
    pub value: T,
    pub target: ResolvedTarget,
    pub attempts: Vec<AttemptSummary>,
    /// Served by a target other than the first one attempted.
    pub fallback: bool,
}

#[derive(Debug, Default)]
pub struct RouteFailure {
    pub attempts: Vec<AttemptSummary>,
    /// Last error per attempt, in order.
    pub errors: Vec<ProviderError>,
    /// A non-fallback error (e.g. invalid request) that ended routing early.
    pub terminal: Option<ProviderError>,
    /// Earliest moment an open circuit admits a probe again.
    pub retry_after: Option<Duration>,
    pub deadline_exceeded: bool,
}

impl RouteFailure {
    /// Map to the client-facing error, choosing the most informative category.
    pub fn into_gateway_error(self, alias: &str) -> GatewayError {
        if let Some(e) = self.terminal {
            return GatewayError::UpstreamRejected {
                provider: e.provider,
                status: e.status.filter(|s| (400..500).contains(s)).unwrap_or(400),
                message: e.message,
            };
        }
        let real: Vec<&ProviderError> = self
            .errors
            .iter()
            .filter(|e| e.kind != ProviderErrorKind::CircuitOpen)
            .collect();
        let alias = alias.to_owned();
        let attempts = self.attempts;
        if !real.is_empty()
            && real
                .iter()
                .all(|e| e.kind == ProviderErrorKind::ModelNotFound)
        {
            return GatewayError::UpstreamModelNotFound { alias, attempts };
        }
        if self.deadline_exceeded
            || (!real.is_empty() && real.iter().all(|e| e.kind == ProviderErrorKind::Timeout))
        {
            return GatewayError::UpstreamTimeout { alias, attempts };
        }
        GatewayError::UpstreamUnavailable {
            alias,
            attempts,
            retry_after: self.retry_after,
        }
    }
}

/// Lets an attempt's result annotate its span (GenAI response attributes).
pub trait AttemptOutput {
    fn record_span(&self, _span: &Span) {}
}

impl AttemptOutput for ChatResponse {
    fn record_span(&self, span: &Span) {
        span.record(genai::RESPONSE_ID, self.id.as_str());
        span.record(genai::RESPONSE_MODEL, self.model.as_str());
        span.record(
            genai::RESPONSE_FINISH_REASONS,
            self.finish_reason.as_openai(),
        );
        span.record(genai::USAGE_INPUT_TOKENS, self.usage.input_tokens);
        span.record(genai::USAGE_OUTPUT_TOKENS, self.usage.output_tokens);
    }
}

pub struct Executor<'a> {
    pub providers: &'a HashMap<String, ProviderEntry>,
    pub breakers: &'a BreakerRegistry,
    pub latency: &'a LatencyTracker,
    pub metrics: &'a Metrics,
}

impl Executor<'_> {
    fn record_transition(&self, provider: &str, t: Option<Transition>) {
        if let Some(t) = t {
            self.metrics
                .breaker_transitions
                .with_label_values(&[provider, t.to.as_str()])
                .inc();
            self.metrics
                .breaker_state
                .with_label_values(&[provider])
                .set(t.to.as_gauge());
            tracing::warn!(
                provider,
                from = t.from.as_str(),
                to = t.to.as_str(),
                "circuit breaker transition"
            );
        }
    }

    fn breaker(&self, target: &Target, entry: &ProviderEntry) -> std::sync::Arc<CircuitBreaker> {
        self.breakers
            .get_or_create(&target.provider, &entry.settings.breaker)
    }

    /// Run `op` against the route's targets until one succeeds.
    ///
    /// `op(provider, model)` performs one attempt; it must not retry itself.
    pub async fn run<T, F, Fut>(
        &self,
        route: &ModelRoute,
        deadline: Instant,
        mode: AttemptMode,
        op: F,
    ) -> Result<Routed<T>, Box<RouteFailure>>
    where
        T: AttemptOutput,
        F: Fn(DynProvider, String) -> Fut,
        Fut: Future<Output = Result<T, ProviderError>>,
    {
        let order = order_targets(route.strategy, &route.targets, self.latency);
        let mut failure = RouteFailure::default();
        let mut first_failed = false;

        for (pos, &idx) in order.iter().enumerate() {
            let target = &route.targets[idx];
            let Some(entry) = self.providers.get(&target.provider) else {
                continue; // prevented by config validation
            };
            let breaker = self.breaker(target, entry);
            let settings = &entry.settings;

            for attempt in 0..=settings.max_retries {
                let admission = breaker.try_acquire();
                let transition = match admission {
                    Admission::Allowed(t) => t,
                    Admission::Rejected(wait) => {
                        failure.retry_after =
                            Some(failure.retry_after.map_or(wait, |r| r.min(wait)));
                        let err = ProviderError::new(
                            ProviderErrorKind::CircuitOpen,
                            &target.provider,
                            "circuit breaker is open; provider skipped",
                        );
                        self.metrics
                            .upstream_requests
                            .with_label_values(&[
                                &target.provider,
                                &target.model,
                                err.kind.as_str(),
                            ])
                            .inc();
                        failure.attempts.push(summary(target, &err, Duration::ZERO));
                        failure.errors.push(err);
                        break;
                    }
                };
                self.record_transition(&target.provider, transition);

                let now = Instant::now();
                let remaining = deadline.saturating_duration_since(now);
                if remaining.is_zero() {
                    breaker.on_neutral();
                    failure.deadline_exceeded = true;
                    return Err(Box::new(failure));
                }
                let budget = match mode {
                    AttemptMode::Unary => settings.timeout,
                    AttemptMode::Stream => settings.first_token_timeout,
                };
                let attempt_timeout = budget.min(remaining);

                let span = tracing::info_span!(
                    target: "llm_gateway::upstream",
                    "gen_ai.chat",
                    otel.name = %format!("{} {}", genai::OP_CHAT, target.model),
                    otel.kind = "client",
                    otel.status_code = field::Empty,
                    gen_ai.operation.name = genai::OP_CHAT,
                    gen_ai.system = entry.provider.system(),
                    gen_ai.provider.name = entry.provider.system(),
                    gen_ai.request.model = %target.model,
                    gen_ai.response.id = field::Empty,
                    gen_ai.response.model = field::Empty,
                    gen_ai.response.finish_reasons = field::Empty,
                    gen_ai.usage.input_tokens = field::Empty,
                    gen_ai.usage.output_tokens = field::Empty,
                    error.type = field::Empty,
                    llm_gateway.attempt = attempt,
                    llm_gateway.provider = %target.provider,
                );

                let fut = op(entry.provider.clone(), target.model.clone()).instrument(span.clone());
                let result = match tokio::time::timeout(attempt_timeout, fut).await {
                    Ok(r) => r,
                    Err(_) => Err(ProviderError::timeout(
                        &target.provider,
                        match mode {
                            AttemptMode::Unary => "response",
                            AttemptMode::Stream => "first token",
                        },
                        attempt_timeout,
                    )),
                };
                let elapsed = now.elapsed();

                match result {
                    Ok(value) => {
                        let t = breaker.on_success();
                        self.record_transition(&target.provider, t);
                        self.latency.record(target, elapsed);
                        value.record_span(&span);
                        self.metrics
                            .upstream_requests
                            .with_label_values(&[&target.provider, &target.model, "success"])
                            .inc();
                        self.metrics
                            .upstream_duration
                            .with_label_values(&[&target.provider, &target.model])
                            .observe(elapsed.as_secs_f64());
                        failure.attempts.push(AttemptSummary {
                            provider: target.provider.clone(),
                            model: target.model.clone(),
                            outcome: "success".into(),
                            status: None,
                            upstream_code: None,
                            latency_ms: elapsed.as_millis() as u64,
                        });
                        return Ok(Routed {
                            value,
                            target: ResolvedTarget {
                                provider: target.provider.clone(),
                                system: entry.provider.system(),
                                model: target.model.clone(),
                            },
                            attempts: failure.attempts,
                            fallback: pos > 0 && first_failed,
                        });
                    }
                    Err(err) => {
                        span.record(genai::ERROR_TYPE, err.kind.as_str());
                        span.record("otel.status_code", "error");
                        self.metrics
                            .upstream_requests
                            .with_label_values(&[
                                &target.provider,
                                &target.model,
                                err.kind.as_str(),
                            ])
                            .inc();
                        tracing::warn!(
                            provider = %target.provider,
                            model = %target.model,
                            attempt,
                            error.kind = err.kind.as_str(),
                            status = err.status,
                            upstream_code = err.upstream_code.as_deref(),
                            "upstream attempt failed: {}", err.message
                        );
                        if err.kind == ProviderErrorKind::Timeout {
                            self.latency.penalize(target, attempt_timeout);
                        }
                        let t = if err.kind.counts_toward_breaker() {
                            breaker.on_failure()
                        } else {
                            breaker.on_neutral();
                            None
                        };
                        self.record_transition(&target.provider, t);
                        failure.attempts.push(summary(target, &err, elapsed));

                        if !err.kind.allows_fallback() {
                            failure.terminal = Some(err);
                            return Err(Box::new(failure));
                        }
                        let retry = err.kind.is_retriable()
                            && attempt < settings.max_retries
                            && breaker.state() == breaker::BreakerState::Closed;
                        let retry_after = err.retry_after;
                        let reason = err.kind.as_str();
                        failure.errors.push(err);
                        if !retry {
                            break;
                        }
                        self.metrics
                            .retries
                            .with_label_values(&[&target.provider, reason])
                            .inc();
                        let delay = backoff_delay(
                            attempt,
                            settings.base_backoff,
                            settings.max_backoff,
                            retry_after,
                        )
                        .min(deadline.saturating_duration_since(Instant::now()));
                        tokio::time::sleep(delay).await;
                    }
                }
            }

            first_failed = true;
            if pos + 1 < order.len() {
                let reason = failure.errors.last().map_or("unknown", |e| e.kind.as_str());
                self.metrics
                    .fallbacks
                    .with_label_values(&[&route.alias, &target.provider, reason])
                    .inc();
            }
        }
        Err(Box::new(failure))
    }
}

fn summary(target: &Target, err: &ProviderError, elapsed: Duration) -> AttemptSummary {
    AttemptSummary {
        provider: target.provider.clone(),
        model: target.model.clone(),
        outcome: err.kind.as_str().into(),
        status: err.status,
        upstream_code: err.upstream_code.clone(),
        latency_ms: elapsed.as_millis() as u64,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::canonical::{ChatRequest, ChatStream, FinishReason, Usage};
    use crate::config::Strategy;
    use crate::providers::Provider;
    use async_trait::async_trait;
    use parking_lot::Mutex;
    use std::collections::VecDeque;
    use std::sync::Arc;

    /// Scripted provider: pops one result per call.
    struct Scripted {
        name: String,
        script: Mutex<VecDeque<Result<(), ProviderErrorKind>>>,
        calls: Mutex<u32>,
    }

    impl Scripted {
        fn new(name: &str, script: Vec<Result<(), ProviderErrorKind>>) -> Arc<Self> {
            Arc::new(Self {
                name: name.into(),
                script: Mutex::new(script.into()),
                calls: Mutex::new(0),
            })
        }
        fn calls(&self) -> u32 {
            *self.calls.lock()
        }
    }

    #[async_trait]
    impl Provider for Scripted {
        fn name(&self) -> &str {
            &self.name
        }
        fn system(&self) -> &'static str {
            "test"
        }
        async fn chat(
            &self,
            model: &str,
            _req: &ChatRequest,
        ) -> Result<ChatResponse, ProviderError> {
            *self.calls.lock() += 1;
            match self.script.lock().pop_front().unwrap_or(Ok(())) {
                Ok(()) => Ok(ChatResponse {
                    id: "r".into(),
                    model: model.into(),
                    content: Some(self.name.clone()),
                    tool_calls: vec![],
                    finish_reason: FinishReason::Stop,
                    usage: Usage::new(1, 1),
                }),
                Err(kind) => Err(ProviderError::new(kind, &self.name, "scripted")),
            }
        }
        async fn chat_stream(&self, _: &str, _: &ChatRequest) -> Result<ChatStream, ProviderError> {
            unimplemented!()
        }
    }

    fn settings(max_retries: u32, threshold: u32) -> ProviderSettings {
        ProviderSettings {
            timeout: Duration::from_secs(5),
            first_token_timeout: Duration::from_secs(5),
            max_retries,
            base_backoff: Duration::from_millis(1),
            max_backoff: Duration::from_millis(2),
            breaker: BreakerConfig {
                failure_threshold: threshold,
                open_ms: 60_000,
                half_open_max_requests: 1,
            },
        }
    }

    fn route(targets: &[&str]) -> ModelRoute {
        ModelRoute {
            alias: "smart".into(),
            description: None,
            strategy: Strategy::Ordered,
            targets: targets
                .iter()
                .map(|p| Target {
                    provider: (*p).into(),
                    model: format!("{p}-model"),
                    weight: 1,
                })
                .collect(),
        }
    }

    struct Fixture {
        providers: HashMap<String, ProviderEntry>,
        breakers: BreakerRegistry,
        latency: LatencyTracker,
        metrics: Metrics,
    }

    impl Fixture {
        fn new(entries: Vec<(Arc<Scripted>, ProviderSettings)>) -> Self {
            Self {
                providers: entries
                    .into_iter()
                    .map(|(p, s)| {
                        (
                            p.name.clone(),
                            ProviderEntry {
                                provider: p,
                                settings: s,
                            },
                        )
                    })
                    .collect(),
                breakers: BreakerRegistry::default(),
                latency: LatencyTracker::default(),
                metrics: Metrics::new(),
            }
        }

        async fn call(
            &self,
            route: &ModelRoute,
        ) -> Result<Routed<ChatResponse>, Box<RouteFailure>> {
            let exec = Executor {
                providers: &self.providers,
                breakers: &self.breakers,
                latency: &self.latency,
                metrics: &self.metrics,
            };
            let req = ChatRequest::new("smart", vec![]);
            exec.run(
                route,
                Instant::now() + Duration::from_secs(10),
                AttemptMode::Unary,
                |p, m| {
                    let req = req.clone();
                    async move { p.chat(&m, &req).await }
                },
            )
            .await
        }
    }

    #[tokio::test]
    async fn retries_then_falls_back() {
        use ProviderErrorKind::*;
        let a = Scripted::new("a", vec![Err(RateLimited), Err(RateLimited)]);
        let b = Scripted::new("b", vec![]);
        let fx = Fixture::new(vec![
            (a.clone(), settings(1, 10)),
            (b.clone(), settings(1, 10)),
        ]);
        let routed = fx.call(&route(&["a", "b"])).await.unwrap();
        assert_eq!(routed.target.provider, "b");
        assert!(routed.fallback);
        assert_eq!(a.calls(), 2, "one retry on the primary");
        let outcomes: Vec<_> = routed.attempts.iter().map(|a| a.outcome.as_str()).collect();
        assert_eq!(outcomes, ["rate_limited", "rate_limited", "success"]);
    }

    #[tokio::test]
    async fn model_not_found_skips_retry_and_breaker() {
        let a = Scripted::new("a", vec![Err(ProviderErrorKind::ModelNotFound); 5]);
        let b = Scripted::new("b", vec![]);
        let fx = Fixture::new(vec![(a.clone(), settings(3, 1)), (b, settings(0, 1))]);
        for _ in 0..3 {
            assert_eq!(
                fx.call(&route(&["a", "b"])).await.unwrap().target.provider,
                "b"
            );
        }
        assert_eq!(a.calls(), 3, "no retries for a retired model");
        assert_eq!(fx.breakers.snapshot()[0].1, breaker::BreakerState::Closed);
    }

    #[tokio::test]
    async fn invalid_request_is_terminal() {
        let a = Scripted::new("a", vec![Err(ProviderErrorKind::InvalidRequest)]);
        let b = Scripted::new("b", vec![]);
        let fx = Fixture::new(vec![(a, settings(2, 5)), (b.clone(), settings(0, 5))]);
        let err = fx.call(&route(&["a", "b"])).await.unwrap_err();
        assert!(err.terminal.is_some());
        assert_eq!(b.calls(), 0);
        assert!(matches!(
            err.into_gateway_error("smart"),
            GatewayError::UpstreamRejected { status: 400, .. }
        ));
    }

    #[tokio::test]
    async fn open_breaker_sheds_provider_and_reports_unavailable() {
        let a = Scripted::new("a", vec![Err(ProviderErrorKind::Overloaded); 10]);
        let fx = Fixture::new(vec![(a.clone(), settings(0, 2))]);
        let r = route(&["a"]);
        for _ in 0..2 {
            fx.call(&r).await.unwrap_err();
        }
        let err = fx.call(&r).await.unwrap_err();
        assert_eq!(a.calls(), 2, "third request never reached the provider");
        assert_eq!(err.attempts[0].outcome, "circuit_open");
        assert!(err.retry_after.is_some());
        let gw = err.into_gateway_error("smart");
        assert!(matches!(gw, GatewayError::UpstreamUnavailable { .. }));
        assert!(gw.retry_after().is_some());
    }

    #[tokio::test]
    async fn all_model_not_found_maps_to_dedicated_error() {
        let a = Scripted::new("a", vec![Err(ProviderErrorKind::ModelNotFound)]);
        let fx = Fixture::new(vec![(a, settings(0, 5))]);
        let err = fx.call(&route(&["a"])).await.unwrap_err();
        assert_eq!(
            err.into_gateway_error("smart").code(),
            "upstream_model_not_found"
        );
    }
}
