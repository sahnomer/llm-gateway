//! Prometheus metrics. One registry per gateway instance (no globals), which
//! keeps tests isolated and allows several gateways in one process.
//!
//! Label cardinality is bounded by config: virtual-key names, aliases,
//! provider names and configured model ids. Never raw user input.

use prometheus::{
    CounterVec, Encoder, GaugeVec, HistogramOpts, HistogramVec, IntCounterVec, IntGaugeVec, Opts,
    Registry, TextEncoder,
};

const LATENCY_BUCKETS: &[f64] = &[
    0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0,
];
const TTFT_BUCKETS: &[f64] = &[
    0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 30.0,
];

pub struct Metrics {
    registry: Registry,
    /// Client requests by key, alias and final status/code.
    pub requests: IntCounterVec,
    /// End-to-end request latency as seen by the client.
    pub request_duration: HistogramVec,
    /// Upstream attempts by provider, model and outcome (`success` / error kind).
    pub upstream_requests: IntCounterVec,
    pub upstream_duration: HistogramVec,
    pub time_to_first_token: HistogramVec,
    pub tokens: IntCounterVec,
    pub cost_usd: CounterVec,
    pub fallbacks: IntCounterVec,
    pub retries: IntCounterVec,
    pub breaker_state: IntGaugeVec,
    pub breaker_transitions: IntCounterVec,
    pub cache_requests: IntCounterVec,
    pub cache_saved_usd: CounterVec,
    pub rate_limited: IntCounterVec,
    pub budget_rejections: IntCounterVec,
    pub budget_spent_usd: GaugeVec,
    pub budget_limit_usd: GaugeVec,
    pub redactions: IntCounterVec,
    pub unpriced_requests: IntCounterVec,
    pub config_reloads: IntCounterVec,
}

fn counter(registry: &Registry, name: &str, help: &str, labels: &[&str]) -> IntCounterVec {
    let c = IntCounterVec::new(Opts::new(name, help), labels).expect("valid metric");
    registry
        .register(Box::new(c.clone()))
        .expect("unique metric");
    c
}

fn fcounter(registry: &Registry, name: &str, help: &str, labels: &[&str]) -> CounterVec {
    let c = CounterVec::new(Opts::new(name, help), labels).expect("valid metric");
    registry
        .register(Box::new(c.clone()))
        .expect("unique metric");
    c
}

fn histogram(
    registry: &Registry,
    name: &str,
    help: &str,
    labels: &[&str],
    buckets: &[f64],
) -> HistogramVec {
    let h = HistogramVec::new(
        HistogramOpts::new(name, help).buckets(buckets.to_vec()),
        labels,
    )
    .expect("valid metric");
    registry
        .register(Box::new(h.clone()))
        .expect("unique metric");
    h
}

fn gauge(registry: &Registry, name: &str, help: &str, labels: &[&str]) -> GaugeVec {
    let g = GaugeVec::new(Opts::new(name, help), labels).expect("valid metric");
    registry
        .register(Box::new(g.clone()))
        .expect("unique metric");
    g
}

impl Metrics {
    pub fn new() -> Self {
        let r = Registry::new_custom(Some("llm_gateway".into()), None).expect("valid registry");
        let breaker_state = IntGaugeVec::new(
            Opts::new(
                "breaker_state",
                "Circuit breaker state per provider (0=closed, 1=open, 2=half_open)",
            ),
            &["provider"],
        )
        .expect("valid metric");
        r.register(Box::new(breaker_state.clone()))
            .expect("unique metric");

        Self {
            requests: counter(
                &r,
                "requests_total",
                "Client requests",
                &["key", "model", "status", "code"],
            ),
            request_duration: histogram(
                &r,
                "request_duration_seconds",
                "End-to-end client request latency",
                &["model", "stream"],
                LATENCY_BUCKETS,
            ),
            upstream_requests: counter(
                &r,
                "upstream_requests_total",
                "Upstream attempts by outcome",
                &["provider", "model", "outcome"],
            ),
            upstream_duration: histogram(
                &r,
                "upstream_duration_seconds",
                "Upstream attempt latency (non-streaming: full response; streaming: time to first token)",
                &["provider", "model"],
                LATENCY_BUCKETS,
            ),
            time_to_first_token: histogram(
                &r,
                "time_to_first_token_seconds",
                "Time from request start to the first streamed token",
                &["provider", "model"],
                TTFT_BUCKETS,
            ),
            tokens: counter(
                &r,
                "tokens_total",
                "Tokens by direction",
                &["key", "model", "direction"],
            ),
            cost_usd: fcounter(&r, "cost_usd_total", "Spend in USD", &["key", "model"]),
            fallbacks: counter(
                &r,
                "fallbacks_total",
                "Moves from one target to the next",
                &["model", "from_provider", "reason"],
            ),
            retries: counter(
                &r,
                "retries_total",
                "Same-target retries",
                &["provider", "reason"],
            ),
            breaker_state,
            breaker_transitions: counter(
                &r,
                "breaker_transitions_total",
                "Circuit breaker transitions",
                &["provider", "to"],
            ),
            cache_requests: counter(
                &r,
                "cache_requests_total",
                "Response cache lookups (hit ratio = hit / (hit + miss))",
                &["result"],
            ),
            cache_saved_usd: fcounter(
                &r,
                "cache_saved_usd_total",
                "Estimated spend avoided by cache hits",
                &["key"],
            ),
            rate_limited: counter(
                &r,
                "rate_limited_total",
                "Requests rejected by gateway rate limits",
                &["key", "limit"],
            ),
            budget_rejections: counter(
                &r,
                "budget_rejections_total",
                "Requests rejected by budget",
                &["key"],
            ),
            budget_spent_usd: gauge(
                &r,
                "budget_spent_usd",
                "Spend in the current budget period",
                &["key"],
            ),
            budget_limit_usd: gauge(
                &r,
                "budget_limit_usd",
                "Configured monthly budget",
                &["key"],
            ),
            redactions: counter(
                &r,
                "redactions_total",
                "PII redactions applied to prompts",
                &["rule"],
            ),
            unpriced_requests: counter(
                &r,
                "unpriced_requests_total",
                "Requests whose model has no price configured",
                &["model"],
            ),
            config_reloads: counter(
                &r,
                "config_reloads_total",
                "Config reload attempts",
                &["result"],
            ),
            registry: r,
        }
    }

    pub fn render(&self) -> String {
        let mut buf = Vec::new();
        TextEncoder::new()
            .encode(&self.registry.gather(), &mut buf)
            .expect("text encoding cannot fail");
        String::from_utf8(buf).expect("prometheus text is utf-8")
    }
}

impl Default for Metrics {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_with_namespace() {
        let m = Metrics::new();
        m.requests
            .with_label_values(&["k", "smart", "200", ""])
            .inc();
        m.breaker_state.with_label_values(&["bedrock"]).set(1);
        let out = m.render();
        assert!(out.contains(
            "llm_gateway_requests_total{code=\"\",key=\"k\",model=\"smart\",status=\"200\"} 1"
        ));
        assert!(out.contains("llm_gateway_breaker_state{provider=\"bedrock\"} 1"));
    }
}
