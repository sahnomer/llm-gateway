//! The request pipeline, independent of HTTP:
//!
//! resolve alias → authorize → budget → rate limit → prompt hooks → cache →
//! route (retry / fallback / breaker) → account (tokens, cost) → log.

use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use chrono::Utc;
use futures::{Stream, StreamExt};
use tokio::time::Instant;
use tracing::{Instrument, Span, field};

use crate::canonical::{
    ChatRequest, ChatResponse, ChatStream, StreamAccumulator, StreamEvent, Usage,
};
use crate::config::CacheScope;
use crate::controls::budget::{BudgetStatus, evaluate, next_period_start, period_of};
use crate::controls::cache::cache_key;
use crate::error::{GatewayError, ProviderError};
use crate::providers::DynProvider;
use crate::routing::{AttemptMode, AttemptOutput, Executor, ResolvedTarget};
use crate::state::{AppState, Runtime, VirtualKey};
use crate::telemetry::access_log::AccessLogRecord;
use crate::telemetry::genai;

/// Per-request identity established by the HTTP layer.
#[derive(Debug, Clone)]
pub struct CallContext {
    pub request_id: String,
    pub key: Arc<VirtualKey>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheStatus {
    Hit,
    Miss,
    Bypass,
}

impl CacheStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Hit => "hit",
            Self::Miss => "miss",
            Self::Bypass => "bypass",
        }
    }
}

/// Metadata surfaced to clients as `x-llm-gateway-*` response headers.
#[derive(Debug, Clone)]
pub struct ResponseMeta {
    pub provider: Option<String>,
    pub model: Option<String>,
    pub attempts: usize,
    pub fallback: bool,
    pub cache: CacheStatus,
    /// `soft_limit_reached` or `budget_exhausted` (soft enforcement).
    pub budget_warning: Option<&'static str>,
}

pub type EventStream = Pin<Box<dyn Stream<Item = Result<StreamEvent, ProviderError>> + Send>>;

pub enum ChatOutcome {
    Complete {
        response: ChatResponse,
        meta: ResponseMeta,
    },
    /// The stream is primed (first token received) and accounts for itself on completion.
    Stream {
        stream: EventStream,
        meta: ResponseMeta,
    },
}

/// A primed upstream stream: the events read so far plus the remainder.
struct PrimedStream {
    buffered: Vec<StreamEvent>,
    rest: ChatStream,
}

impl AttemptOutput for PrimedStream {}

async fn prime(
    provider: DynProvider,
    model: String,
    req: Arc<ChatRequest>,
) -> Result<PrimedStream, ProviderError> {
    let mut rest = provider.chat_stream(&model, &req).await?;
    let mut buffered = Vec::new();
    // Read until the first content event so that errors and stalls before the
    // first token can still fall back to another target.
    while let Some(item) = rest.next().await {
        let ev = item?;
        let content = ev.is_content();
        buffered.push(ev);
        if content {
            break;
        }
    }
    Ok(PrimedStream { buffered, rest })
}

fn new_log(
    request_id: &str,
    key: Option<&VirtualKey>,
    model: &str,
    stream: bool,
) -> AccessLogRecord {
    AccessLogRecord {
        ts: Utc::now(),
        source: "llm-gateway".into(),
        level: "info".into(),
        message: String::new(),
        request_id: request_id.to_owned(),
        key: key.map(|k| k.name.clone()),
        team: key.and_then(|k| k.team.clone()),
        model: model.to_owned(),
        provider: None,
        provider_model: None,
        status: 200,
        error_code: None,
        error_source: None,
        stream,
        cache: CacheStatus::Bypass.as_str().into(),
        attempts: Vec::new(),
        fallback: false,
        latency_ms: 0,
        ttft_ms: None,
        input_tokens: 0,
        output_tokens: 0,
        cost_usd: 0.0,
        budget_spent_usd: None,
        budget_limit_usd: None,
        redactions: 0,
    }
}

/// Fill derived fields, emit the access log line and request metrics.
fn emit(state: &AppState, mut log: AccessLogRecord, started: Instant) {
    let elapsed = started.elapsed();
    log.latency_ms = elapsed.as_millis() as u64;
    log.level = match log.status {
        500.. => "error",
        400.. => "warn",
        _ if log.fallback || log.error_code.is_some() => "warn",
        _ => "info",
    }
    .into();
    log.message = format!(
        "POST /v1/chat/completions {} model={} provider={} attempts={}{}",
        log.status,
        log.model,
        log.provider.as_deref().unwrap_or("-"),
        log.attempts.len(),
        log.error_code
            .as_deref()
            .map(|c| format!(" error={c}"))
            .unwrap_or_default(),
    );
    let metrics = state.metrics();
    metrics
        .requests
        .with_label_values(&[
            log.key.as_deref().unwrap_or(""),
            &log.model,
            &log.status.to_string(),
            log.error_code.as_deref().unwrap_or(""),
        ])
        .inc();
    metrics
        .request_duration
        .with_label_values(&[
            log.model.as_str(),
            if log.stream { "true" } else { "false" },
        ])
        .observe(elapsed.as_secs_f64());
    state.shared().access_log.write(&log);
}

/// Record a request rejected before the pipeline ran (bad key, malformed body).
pub fn record_rejection(
    state: &AppState,
    request_id: &str,
    key: Option<&VirtualKey>,
    model: &str,
    err: &GatewayError,
) {
    let log = AccessLogRecord {
        status: err.status().as_u16(),
        error_code: Some(err.code().into()),
        error_source: Some(err.error_source().into()),
        ..new_log(request_id, key, model, false)
    };
    emit(state, log, Instant::now());
}

/// Book usage and cost; returns the cost in USD.
fn account(
    state: &AppState,
    runtime: &Runtime,
    key: &VirtualKey,
    provider_model: &str,
    usage: Usage,
    est_tokens: u64,
    cache_hit: bool,
) -> f64 {
    let shared = state.shared();
    let metrics = &shared.metrics;
    let price = runtime.pricing.cost(provider_model, usage);
    if price.is_none() && !cache_hit {
        metrics
            .unpriced_requests
            .with_label_values(&[provider_model])
            .inc();
    }
    let cost = if cache_hit { 0.0 } else { price.unwrap_or(0.0) };
    if cache_hit {
        if let Some(saved) = price {
            metrics
                .cache_saved_usd
                .with_label_values(&[&key.name])
                .inc_by(saved);
        }
        shared.rate_limiter.settle(&key.name, est_tokens, 0);
        shared.usage.record(
            &key.name,
            provider_model,
            Usage::default(),
            0.0,
            true,
            Utc::now(),
        );
    } else {
        metrics
            .tokens
            .with_label_values(&[&key.name, provider_model, "input"])
            .inc_by(usage.input_tokens);
        metrics
            .tokens
            .with_label_values(&[&key.name, provider_model, "output"])
            .inc_by(usage.output_tokens);
        metrics
            .cost_usd
            .with_label_values(&[&key.name, provider_model])
            .inc_by(cost);
        shared
            .rate_limiter
            .settle(&key.name, est_tokens, usage.total());
        shared
            .usage
            .record(&key.name, provider_model, usage, cost, false, Utc::now());
    }
    if key.budget.is_some() {
        let spent = shared.usage.spent(&key.name, &period_of(Utc::now()));
        metrics
            .budget_spent_usd
            .with_label_values(&[&key.name])
            .set(spent);
    }
    cost
}

fn check_budget(
    state: &AppState,
    key: &VirtualKey,
    log: &mut AccessLogRecord,
) -> Result<Option<&'static str>, GatewayError> {
    let Some(budget) = key.budget else {
        return Ok(None);
    };
    let now = Utc::now();
    let spent = state.shared().usage.spent(&key.name, &period_of(now));
    log.budget_spent_usd = Some(spent);
    log.budget_limit_usd = Some(budget.monthly_usd);
    match evaluate(&budget, spent) {
        BudgetStatus::WithinBudget => Ok(None),
        BudgetStatus::SoftLimitReached => Ok(Some("soft_limit_reached")),
        BudgetStatus::Exhausted { enforce: false } => Ok(Some("budget_exhausted")),
        BudgetStatus::Exhausted { enforce: true } => {
            state
                .metrics()
                .budget_rejections
                .with_label_values(&[&key.name])
                .inc();
            Err(GatewayError::BudgetExceeded {
                key: key.name.clone(),
                spent_usd: spent,
                budget_usd: budget.monthly_usd,
                resets_at: next_period_start(now).to_rfc3339(),
            })
        }
    }
}

/// Run one chat completion through the full pipeline.
pub async fn chat(
    state: &AppState,
    ctx: CallContext,
    req: ChatRequest,
) -> Result<ChatOutcome, GatewayError> {
    let started = Instant::now();
    let mut log = new_log(&ctx.request_id, Some(&ctx.key), &req.model, req.stream);
    let span = tracing::info_span!(
        target: "llm_gateway::request",
        "llm_gateway.chat",
        otel.name = %format!("{} {}", genai::OP_CHAT, req.model),
        otel.kind = "server",
        otel.status_code = field::Empty,
        gen_ai.operation.name = genai::OP_CHAT,
        gen_ai.request.model = %req.model,
        gen_ai.request.max_tokens = req.max_tokens,
        gen_ai.request.temperature = req.temperature,
        gen_ai.request.top_p = req.top_p,
        gen_ai.system = field::Empty,
        gen_ai.provider.name = field::Empty,
        gen_ai.response.model = field::Empty,
        gen_ai.usage.input_tokens = field::Empty,
        gen_ai.usage.output_tokens = field::Empty,
        error.type = field::Empty,
        llm_gateway.key = %ctx.key.name,
        llm_gateway.request_id = %ctx.request_id,
        llm_gateway.cost_usd = field::Empty,
    );
    let result = pipeline(state, &ctx, req, &mut log, started, &span)
        .instrument(span.clone())
        .await;
    match result {
        Ok(outcome @ ChatOutcome::Complete { .. }) => {
            emit(state, log, started);
            Ok(outcome)
        }
        // The stream's finalizer emits the log when the stream ends.
        Ok(outcome @ ChatOutcome::Stream { .. }) => Ok(outcome),
        Err(e) => {
            span.record(genai::ERROR_TYPE, e.code());
            span.record("otel.status_code", "error");
            log.status = e.status().as_u16();
            log.error_code = Some(e.code().into());
            log.error_source = Some(e.error_source().into());
            if log.attempts.is_empty() {
                log.attempts = e.attempts().to_vec();
            }
            emit(state, log, started);
            Err(e)
        }
    }
}

async fn pipeline(
    state: &AppState,
    ctx: &CallContext,
    mut req: ChatRequest,
    log: &mut AccessLogRecord,
    started: Instant,
    span: &Span,
) -> Result<ChatOutcome, GatewayError> {
    let runtime = state.runtime();
    let shared = state.shared();
    let key = &ctx.key;

    let route =
        runtime
            .routes
            .get(&req.model)
            .cloned()
            .ok_or_else(|| GatewayError::ModelNotFound {
                model: req.model.clone(),
            })?;
    if !key.allows(&route.alias) {
        return Err(GatewayError::ModelNotAllowed {
            model: route.alias.clone(),
            key: key.name.clone(),
        });
    }

    let budget_warning = check_budget(state, key, log)?;

    let est_tokens = req.estimate_input_tokens() + u64::from(req.max_tokens.unwrap_or(0));
    if let Some(rl) = &key.rate_limit
        && let Err(rej) = shared.rate_limiter.check(&key.name, rl, est_tokens)
    {
        shared
            .metrics
            .rate_limited
            .with_label_values(&[&key.name, rej.limit.as_str()])
            .inc();
        return Err(GatewayError::RateLimited {
            key: key.name.clone(),
            limit: rej.limit,
            retry_after: rej.retry_after,
        });
    }

    for hook in &runtime.hooks {
        for (rule, n) in hook.apply(&mut req) {
            shared
                .metrics
                .redactions
                .with_label_values(&[&rule])
                .inc_by(u64::from(n));
            log.redactions += n;
        }
    }

    let cache_cfg = &runtime.config.cache;
    let cache_key = (cache_cfg.enabled && !req.stream).then(|| {
        let scope = (cache_cfg.scope == CacheScope::PerKey).then_some(key.name.as_str());
        cache_key(scope, &req)
    });
    if let Some(ck) = &cache_key {
        if let Some(hit) = shared.cache.get(ck).await {
            shared
                .metrics
                .cache_requests
                .with_label_values(&["hit"])
                .inc();
            account(
                state, &runtime, key, &hit.model, hit.usage, est_tokens, true,
            );
            log.cache = CacheStatus::Hit.as_str().into();
            log.provider_model = Some(hit.model.clone());
            let meta = ResponseMeta {
                provider: None,
                model: Some(hit.model.clone()),
                attempts: 0,
                fallback: false,
                cache: CacheStatus::Hit,
                budget_warning,
            };
            return Ok(ChatOutcome::Complete {
                response: hit,
                meta,
            });
        }
        shared
            .metrics
            .cache_requests
            .with_label_values(&["miss"])
            .inc();
        log.cache = CacheStatus::Miss.as_str().into();
    }

    let executor = Executor {
        providers: &runtime.providers,
        breakers: &shared.breakers,
        latency: &shared.latency,
        metrics: &shared.metrics,
    };
    let deadline = started + runtime.config.server.request_timeout();
    let req = Arc::new(req);

    if req.stream {
        let routed = executor
            .run(&route, deadline, AttemptMode::Stream, |p, m| {
                prime(p, m, req.clone())
            })
            .await;
        let routed = match routed {
            Ok(r) => r,
            Err(failure) => {
                log.attempts = failure.attempts.clone();
                return Err(failure.into_gateway_error(&route.alias));
            }
        };
        let ttft = started.elapsed();
        shared
            .metrics
            .time_to_first_token
            .with_label_values(&[&routed.target.provider, &routed.target.model])
            .observe(ttft.as_secs_f64());
        record_target(span, &routed.target);
        log.ttft_ms = Some(ttft.as_millis() as u64);
        log.attempts = routed.attempts.clone();
        log.fallback = routed.fallback;
        log.provider = Some(routed.target.provider.clone());
        log.provider_model = Some(routed.target.model.clone());

        let idle_timeout = runtime
            .providers
            .get(&routed.target.provider)
            .map_or(Duration::from_secs(60), |e| e.settings.timeout);
        let meta = ResponseMeta {
            provider: Some(routed.target.provider.clone()),
            model: Some(routed.target.model.clone()),
            attempts: routed.attempts.len(),
            fallback: routed.fallback,
            cache: CacheStatus::Bypass,
            budget_warning,
        };
        let finalizer = StreamFinalizer {
            state: state.clone(),
            runtime: runtime.clone(),
            key: key.clone(),
            log: Some(log.clone()),
            target: routed.target,
            est_tokens,
            est_input: req.estimate_input_tokens(),
            started,
            acc: StreamAccumulator::default(),
            span: span.clone(),
        };
        let stream = finalized_stream(routed.value, finalizer, idle_timeout);
        return Ok(ChatOutcome::Stream { stream, meta });
    }

    let routed = executor
        .run(&route, deadline, AttemptMode::Unary, |p, m| {
            let req = req.clone();
            async move { p.chat(&m, &req).await }
        })
        .await;
    let routed = match routed {
        Ok(r) => r,
        Err(failure) => {
            log.attempts = failure.attempts.clone();
            return Err(failure.into_gateway_error(&route.alias));
        }
    };
    let response = routed.value;
    record_target(span, &routed.target);
    span.record(genai::RESPONSE_MODEL, response.model.as_str());
    span.record(genai::USAGE_INPUT_TOKENS, response.usage.input_tokens);
    span.record(genai::USAGE_OUTPUT_TOKENS, response.usage.output_tokens);
    let cost = account(
        state,
        &runtime,
        key,
        &routed.target.model,
        response.usage,
        est_tokens,
        false,
    );
    span.record("llm_gateway.cost_usd", cost);

    let cache_status = if cache_key.is_some() {
        CacheStatus::Miss
    } else {
        CacheStatus::Bypass
    };
    if let Some(ck) = cache_key {
        shared
            .cache
            .put(
                ck,
                response.clone(),
                Duration::from_secs(cache_cfg.ttl_secs),
            )
            .await;
    }

    log.attempts = routed.attempts.clone();
    log.fallback = routed.fallback;
    log.provider = Some(routed.target.provider.clone());
    log.provider_model = Some(routed.target.model.clone());
    log.input_tokens = response.usage.input_tokens;
    log.output_tokens = response.usage.output_tokens;
    log.cost_usd = cost;
    if let Some(spent) = log.budget_spent_usd.as_mut() {
        *spent += cost;
    }
    let meta = ResponseMeta {
        provider: Some(routed.target.provider.clone()),
        model: Some(routed.target.model.clone()),
        attempts: routed.attempts.len(),
        fallback: routed.fallback,
        cache: cache_status,
        budget_warning,
    };
    Ok(ChatOutcome::Complete { response, meta })
}

fn record_target(span: &Span, target: &ResolvedTarget) {
    span.record(genai::SYSTEM, target.system);
    span.record(genai::PROVIDER_NAME, target.system);
    span.record(genai::RESPONSE_MODEL, target.model.as_str());
}

/// Accounts for a stream when it completes, fails, or the client disconnects.
struct StreamFinalizer {
    state: AppState,
    runtime: Arc<Runtime>,
    key: Arc<VirtualKey>,
    log: Option<AccessLogRecord>,
    target: ResolvedTarget,
    est_tokens: u64,
    est_input: u64,
    started: Instant,
    acc: StreamAccumulator,
    span: Span,
}

#[derive(Debug, Clone, Copy)]
enum StreamEnd<'a> {
    Completed,
    Failed(&'a ProviderError),
    ClientDisconnected,
}

impl StreamFinalizer {
    fn observe(&mut self, ev: &StreamEvent) {
        self.acc.push(ev);
    }

    fn finish(&mut self, end: StreamEnd<'_>) {
        let Some(mut log) = self.log.take() else {
            return;
        };
        // Providers report usage at the end; estimate if the stream was cut short.
        let usage = self
            .acc
            .usage()
            .unwrap_or_else(|| Usage::new(self.est_input, self.acc.estimate_output_tokens()));
        let cost = account(
            &self.state,
            &self.runtime,
            &self.key,
            &self.target.model,
            usage,
            self.est_tokens,
            false,
        );
        self.span
            .record(genai::USAGE_INPUT_TOKENS, usage.input_tokens);
        self.span
            .record(genai::USAGE_OUTPUT_TOKENS, usage.output_tokens);
        self.span.record("llm_gateway.cost_usd", cost);
        log.input_tokens = usage.input_tokens;
        log.output_tokens = usage.output_tokens;
        log.cost_usd = cost;
        if let Some(spent) = log.budget_spent_usd.as_mut() {
            *spent += cost;
        }
        match end {
            StreamEnd::Completed => {}
            StreamEnd::Failed(e) => {
                // Headers were already sent with 200; record the mid-stream failure.
                log.error_code = Some(format!("stream_{}", e.kind.as_str()));
                log.error_source = Some("upstream".into());
                self.span.record(genai::ERROR_TYPE, e.kind.as_str());
            }
            StreamEnd::ClientDisconnected => {
                log.status = 499;
                log.error_code = Some("client_disconnected".into());
                log.error_source = Some("client".into());
            }
        }
        emit(&self.state, log, self.started);
    }
}

impl Drop for StreamFinalizer {
    fn drop(&mut self) {
        self.finish(StreamEnd::ClientDisconnected);
    }
}

fn finalized_stream(
    primed: PrimedStream,
    finalizer: StreamFinalizer,
    idle_timeout: Duration,
) -> EventStream {
    let PrimedStream { buffered, mut rest } = primed;
    let provider = finalizer.target.provider.clone();
    Box::pin(async_stream::stream! {
        let mut fin = finalizer;
        for ev in buffered {
            fin.observe(&ev);
            yield Ok(ev);
        }
        loop {
            match tokio::time::timeout(idle_timeout, rest.next()).await {
                Ok(Some(Ok(ev))) => {
                    fin.observe(&ev);
                    yield Ok(ev);
                }
                Ok(Some(Err(e))) => {
                    fin.finish(StreamEnd::Failed(&e));
                    yield Err(e);
                    return;
                }
                Ok(None) => break,
                Err(_) => {
                    let e = ProviderError::timeout(&provider, "next stream event", idle_timeout);
                    fin.finish(StreamEnd::Failed(&e));
                    yield Err(e);
                    return;
                }
            }
        }
        fin.finish(StreamEnd::Completed);
    })
}
