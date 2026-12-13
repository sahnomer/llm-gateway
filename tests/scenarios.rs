//! `scenarios/llm/provider-degradation`: one symptom ("the LLM is down/slow"),
//! four root causes. Each variant is simulated against mock providers and the
//! gateway must (a) do the right thing and (b) leave evidence that tells the
//! variants apart — the same evidence the offline fixtures contain.

mod common;

use std::collections::BTreeSet;
use std::path::PathBuf;
use std::time::Duration;

use common::*;
use llm_gateway::telemetry::access_log::AccessLogRecord;
use serde_json::{Value, json};
use wiremock::matchers::{method, path_regex};
use wiremock::{Mock, MockServer, ResponseTemplate};

const SONNET_BR: &str = "global.anthropic.claude-sonnet-5-5";
const LEGACY_BR: &str = "anthropic.claude-3-sonnet-20240229-v1:0";

struct Mocks {
    bedrock: MockServer,
    anthropic: MockServer,
    openai: MockServer,
}

impl Mocks {
    async fn start() -> Self {
        Self {
            bedrock: MockServer::start().await,
            anthropic: MockServer::start().await,
            openai: MockServer::start().await,
        }
    }

    /// Gateway config shared by all variants; `extra` appends routes/keys.
    fn config(&self, anthropic_extra: &str, extra: &str) -> String {
        format!(
            r#"
            [retry]
            max_retries = 1
            base_backoff_ms = 1
            max_backoff_ms = 5

            [providers.bedrock-us]
            kind = "bedrock"
            region = "us-east-1"
            endpoint_url = "{bedrock}"
            breaker = {{ failure_threshold = 3, open_ms = 60000 }}

            [providers.anthropic]
            kind = "anthropic"
            base_url = "{anthropic}"
            api_key = "sk-ant-test"
            {anthropic_extra}

            [providers.openai]
            kind = "openai"
            base_url = "{openai}/v1"

            [[models]]
            alias = "smart"
            targets = [
              {{ provider = "bedrock-us", model = "{SONNET_BR}" }},
              {{ provider = "anthropic", model = "claude-sonnet-5-5" }},
            ]

            [pricing]
            "{SONNET_BR}" = {{ input_per_mtok = 2.0, output_per_mtok = 10.0 }}
            "claude-sonnet-5-5" = {{ input_per_mtok = 2.0, output_per_mtok = 10.0 }}

            [[keys]]
            name = "search-team"
            team = "search"
            key = "sk-search"

            {extra}
            "#,
            bedrock = self.bedrock.uri(),
            anthropic = self.anthropic.uri(),
            openai = self.openai.uri(),
        )
    }

    async fn bedrock_calls(&self) -> usize {
        self.bedrock.received_requests().await.unwrap().len()
    }
}

fn outcomes(rec: &AccessLogRecord) -> Vec<&str> {
    rec.attempts.iter().map(|a| a.outcome.as_str()).collect()
}

// ------------------------------------------------------------ bedrock-throttling

#[tokio::test]
async fn bedrock_throttling_retries_opens_breaker_and_falls_back() {
    let m = Mocks::start().await;
    Mock::given(method("POST"))
        .respond_with(bedrock_error(
            429,
            "ThrottlingException",
            "Too many tokens, please wait before trying again.",
        ))
        .mount(&m.bedrock)
        .await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_json(anthropic_message(
            "claude-sonnet-5-5",
            "served by fallback",
            40,
            10,
        )))
        .mount(&m.anthropic)
        .await;
    let gw = TestGateway::start(&m.config("", "")).await;

    for i in 0..4 {
        let resp = gw
            .chat("sk-search", user_msg("smart", &format!("question {i}")))
            .await;
        assert_eq!(resp.status(), 200, "the app never sees the throttling");
        assert_eq!(resp.headers()["x-llm-gateway-provider"], "anthropic");
        assert_eq!(resp.headers()["x-llm-gateway-fallback"], "true");
    }

    // 1st request: 2 throttled attempts (1 retry). 2nd: 3rd consecutive failure
    // opens the breaker, no retry. 3rd/4th: bedrock is shed without a call.
    assert_eq!(m.bedrock_calls().await, 3);
    let logs = gw.wait_for_logs(4).await;
    assert_eq!(
        outcomes(&logs[0]),
        ["rate_limited", "rate_limited", "success"]
    );
    assert_eq!(
        logs[0].attempts[0].upstream_code.as_deref(),
        Some("ThrottlingException")
    );
    assert_eq!(logs[0].attempts[0].status, Some(429));
    assert_eq!(outcomes(&logs[1]), ["rate_limited", "success"]);
    assert_eq!(outcomes(&logs[2]), ["circuit_open", "success"]);
    assert_eq!(outcomes(&logs[3]), ["circuit_open", "success"]);
    assert!(logs.iter().all(|l| l.fallback && l.level == "warn"));
    assert!(
        logs.iter()
            .all(|l| l.error_source.as_deref() != Some("rate_limit")),
        "not a gateway quota"
    );

    let metrics = gw.metrics().await;
    assert_eq!(
        metric_value(
            &metrics,
            "llm_gateway_breaker_state",
            &[("provider", "bedrock-us")]
        ),
        Some(1.0)
    );
    assert_eq!(
        metric_value(
            &metrics,
            "llm_gateway_upstream_requests_total",
            &[("provider", "bedrock-us"), ("outcome", "rate_limited")]
        ),
        Some(3.0)
    );
    assert_eq!(
        metric_value(
            &metrics,
            "llm_gateway_fallbacks_total",
            &[("from_provider", "bedrock-us"), ("reason", "circuit_open")]
        ),
        Some(2.0)
    );
    assert_eq!(
        metric_value(
            &metrics,
            "llm_gateway_retries_total",
            &[("provider", "bedrock-us")]
        ),
        Some(1.0)
    );
}

#[tokio::test]
async fn bedrock_throttling_with_no_healthy_fallback_is_a_clear_upstream_503() {
    let m = Mocks::start().await;
    Mock::given(method("POST"))
        .respond_with(bedrock_error(
            429,
            "ThrottlingException",
            "Too many requests, please wait before trying again.",
        ))
        .mount(&m.bedrock)
        .await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(429).set_body_json(anthropic_error(
            "rate_limit_error",
            "Number of request tokens has exceeded your per-minute rate limit",
        )))
        .mount(&m.anthropic)
        .await;
    let gw = TestGateway::start(&m.config("", "")).await;

    let mut last = None;
    for _ in 0..3 {
        last = Some(gw.chat("sk-search", user_msg("smart", "hi")).await);
    }
    let resp = last.unwrap();
    assert_eq!(resp.status(), 503);
    assert_eq!(resp.headers()["x-llm-gateway-error-source"], "upstream");
    assert!(
        resp.headers().contains_key("retry-after"),
        "open breaker advertises when to retry"
    );
    let body: Value = resp.json().await.unwrap();
    assert_eq!(body["error"]["code"], "upstream_unavailable");
    let msg = body["error"]["message"].as_str().unwrap();
    assert!(
        msg.contains("bedrock-us") && msg.contains("circuit_open"),
        "{msg}"
    );
    assert!(body["error"]["attempts"].as_array().unwrap().len() >= 2);
}

#[tokio::test]
async fn bedrock_stream_throttled_before_first_token_falls_back() {
    let m = Mocks::start().await;
    Mock::given(method("POST"))
        .and(path_regex(r"/converse-stream$"))
        .respond_with(bedrock_stream_response(&[
            ("messageStart", json!({"role": "assistant"})),
            (
                "throttlingException",
                json!({"message": "Too many tokens, please wait before trying again."}),
            ),
        ]))
        .mount(&m.bedrock)
        .await;
    Mock::given(method("POST"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(anthropic_sse(
                    "claude-sonnet-5-5",
                    &["still ", "here"],
                    20,
                    4,
                )),
        )
        .mount(&m.anthropic)
        .await;
    let gw = TestGateway::start(&m.config("", "")).await;
    let resp = gw
        .chat("sk-search", json!({"model": "smart", "stream": true, "messages": [{"role": "user", "content": "hi"}]}))
        .await;
    assert_eq!(resp.status(), 200);
    assert_eq!(resp.headers()["x-llm-gateway-provider"], "anthropic");
    let (payloads, done) = sse_payloads(&resp.text().await.unwrap());
    assert!(done);
    assert_eq!(sse_text(&payloads), "still here");
    let log = &gw.wait_for_logs(1).await[0];
    assert_eq!(outcomes(log), ["rate_limited", "rate_limited", "success"]);
    assert_eq!(
        log.attempts[0].upstream_code.as_deref(),
        Some("ThrottlingException")
    );
}

// ------------------------------------------------------------ latency-spike

#[tokio::test]
async fn latency_spike_fails_over_on_first_token_timeout_without_client_errors() {
    let m = Mocks::start().await;
    // Primary answers correctly, just far too late.
    Mock::given(method("POST"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(anthropic_sse("claude-sonnet-5-5", &["slow"], 10, 1))
                .set_delay(Duration::from_millis(1500)),
        )
        .mount(&m.anthropic)
        .await;
    Mock::given(method("POST"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(openai_sse("gpt-4.1-mini", &["fast ", "answer"], 10, 2)),
        )
        .mount(&m.openai)
        .await;
    let extra = r#"
        [[models]]
        alias = "chat"
        targets = [
          { provider = "anthropic", model = "claude-sonnet-5-5" },
          { provider = "openai", model = "gpt-4.1-mini" },
        ]
    "#;
    let gw =
        TestGateway::start(&m.config("first_token_timeout_ms = 200\nmax_retries = 0", extra)).await;
    let started = std::time::Instant::now();
    let resp = gw
        .chat("sk-search", json!({"model": "chat", "stream": true, "messages": [{"role": "user", "content": "hi"}]}))
        .await;
    assert_eq!(resp.status(), 200);
    assert_eq!(resp.headers()["x-llm-gateway-provider"], "openai");
    let (payloads, _) = sse_payloads(&resp.text().await.unwrap());
    assert_eq!(sse_text(&payloads), "fast answer");
    assert!(
        started.elapsed() < Duration::from_millis(1400),
        "did not wait for the slow primary"
    );

    let log = &gw.wait_for_logs(1).await[0];
    assert_eq!(outcomes(log), ["timeout", "success"]);
    assert!(log.ttft_ms.unwrap() >= 200);
    assert_eq!(log.status, 200);
    let metrics = gw.metrics().await;
    assert_eq!(
        metric_value(
            &metrics,
            "llm_gateway_upstream_requests_total",
            &[("provider", "anthropic"), ("outcome", "timeout")]
        ),
        Some(1.0)
    );
}

#[tokio::test]
async fn latency_spike_without_timeout_is_visible_only_in_ttft() {
    let m = Mocks::start().await;
    Mock::given(method("POST"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(anthropic_sse("claude-sonnet-5-5", &["eventually"], 10, 1))
                .set_delay(Duration::from_millis(450)),
        )
        .mount(&m.anthropic)
        .await;
    let extra = r#"
        [[models]]
        alias = "chat"
        targets = [{ provider = "anthropic", model = "claude-sonnet-5-5" }]
    "#;
    let gw = TestGateway::start(&m.config("", extra)).await;
    let resp = gw
        .chat("sk-search", json!({"model": "chat", "stream": true, "messages": [{"role": "user", "content": "hi"}]}))
        .await;
    assert_eq!(resp.status(), 200);
    let _ = resp.text().await.unwrap();
    let log = &gw.wait_for_logs(1).await[0];
    assert!(
        log.error_code.is_none() && !log.fallback && log.level == "info",
        "no error signal at all"
    );
    assert!(log.ttft_ms.unwrap() >= 450);
    let metrics = gw.metrics().await;
    let labels = [("provider", "anthropic"), ("le", "0.3")];
    assert_eq!(
        metric_value(
            &metrics,
            "llm_gateway_time_to_first_token_seconds_bucket",
            &labels
        ),
        Some(0.0)
    );
    assert_eq!(
        metric_value(
            &metrics,
            "llm_gateway_time_to_first_token_seconds_count",
            &[("provider", "anthropic")]
        ),
        Some(1.0)
    );
}

#[tokio::test]
async fn latency_strategy_moves_traffic_to_the_faster_target() {
    let m = Mocks::start().await;
    Mock::given(method("POST"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_json(anthropic_message("claude-sonnet-5-5", "slow", 5, 5))
                .set_delay(Duration::from_millis(300)),
        )
        .mount(&m.anthropic)
        .await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_json(openai_completion(
            "gpt-4.1-mini",
            "fast",
            5,
            5,
        )))
        .mount(&m.openai)
        .await;
    let extra = r#"
        [[models]]
        alias = "chat"
        strategy = "latency"
        targets = [
          { provider = "anthropic", model = "claude-sonnet-5-5" },
          { provider = "openai", model = "gpt-4.1-mini" },
        ]
    "#;
    let gw = TestGateway::start(&m.config("", extra)).await;
    let mut served = Vec::new();
    for i in 0..5 {
        let resp = gw
            .chat("sk-search", user_msg("chat", &format!("q{i}")))
            .await;
        served.push(
            resp.headers()["x-llm-gateway-provider"]
                .to_str()
                .unwrap()
                .to_owned(),
        );
    }
    // Explore both (unmeasured first), then stick to the fastest.
    assert_eq!(
        served,
        ["anthropic", "openai", "openai", "openai", "openai"]
    );
}

// ------------------------------------------------------------ model-deprecated

#[tokio::test]
async fn model_deprecated_falls_back_without_retry_or_breaker_and_errors_clearly_otherwise() {
    let m = Mocks::start().await;
    Mock::given(method("POST"))
        .and(path_regex(r"^/model/anthropic\.claude-3-sonnet.*/converse$"))
        .respond_with(bedrock_error(
            404,
            "ResourceNotFoundException",
            "This model version has reached the end of its life. Please refer to the AWS documentation for more details.",
        ))
        .mount(&m.bedrock)
        .await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_json(anthropic_message(
            "claude-sonnet-5-5",
            "fine",
            10,
            5,
        )))
        .mount(&m.anthropic)
        .await;
    let extra = format!(
        r#"
        [[models]]
        alias = "legacy-chat"
        targets = [
          {{ provider = "bedrock-us", model = "{LEGACY_BR}" }},
          {{ provider = "anthropic", model = "claude-sonnet-5-5" }},
        ]

        [[models]]
        alias = "summarize"
        targets = [{{ provider = "bedrock-us", model = "{LEGACY_BR}" }}]
        "#
    );
    let gw = TestGateway::start(&m.config("", &extra)).await;

    for _ in 0..4 {
        let resp = gw.chat("sk-search", user_msg("legacy-chat", "hi")).await;
        assert_eq!(resp.status(), 200);
        assert_eq!(resp.headers()["x-llm-gateway-provider"], "anthropic");
    }
    assert_eq!(
        m.bedrock_calls().await,
        4,
        "a retired model is never retried"
    );
    let metrics = gw.metrics().await;
    assert_eq!(
        metric_value(
            &metrics,
            "llm_gateway_breaker_state",
            &[("provider", "bedrock-us")]
        ),
        Some(0.0),
        "4 failures > threshold 3, yet the breaker stays closed: the provider is healthy"
    );

    let resp = gw.chat("sk-search", user_msg("summarize", "hi")).await;
    assert_eq!(resp.status(), 502);
    assert_eq!(resp.headers()["x-llm-gateway-error-source"], "upstream");
    let body: Value = resp.json().await.unwrap();
    assert_eq!(body["error"]["code"], "upstream_model_not_found");
    let msg = body["error"]["message"].as_str().unwrap();
    assert!(
        msg.contains(LEGACY_BR)
            && msg.contains("ResourceNotFoundException")
            && msg.contains("retired"),
        "{msg}"
    );

    let logs = gw.wait_for_logs(5).await;
    assert_eq!(outcomes(&logs[0]), ["model_not_found", "success"]);
    assert_eq!(
        logs[4].error_code.as_deref(),
        Some("upstream_model_not_found")
    );
    assert_eq!(logs[4].attempts[0].status, Some(404));
}

// ------------------------------------------------------------ budget-exhausted

#[tokio::test]
async fn budget_exhausted_is_a_402_not_an_outage() {
    let m = Mocks::start().await;
    // Each call costs 150k * $2/M + 25k * $10/M = $0.55.
    Mock::given(method("POST"))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(bedrock_converse("summary", 150_000, 25_000)),
        )
        .mount(&m.bedrock)
        .await;
    let extra = r#"
        [[keys]]
        name = "support-bot"
        team = "support"
        key = "sk-support"
        budget = { monthly_usd = 0.6, soft_limit_pct = 80.0, enforcement = "hard" }

        [[keys]]
        name = "soft-team"
        key = "sk-soft"
        budget = { monthly_usd = 0.5, enforcement = "soft" }
    "#;
    let gw = TestGateway::start(&m.config("", extra)).await;

    let first = gw
        .chat("sk-support", user_msg("smart", "summarize ticket 1"))
        .await;
    assert_eq!(first.status(), 200);
    assert!(!first.headers().contains_key("x-llm-gateway-budget-warning"));

    // $0.55 of $0.60 spent: past the 80% soft limit, still served with a warning.
    let second = gw
        .chat("sk-support", user_msg("smart", "summarize ticket 2"))
        .await;
    assert_eq!(second.status(), 200);
    assert_eq!(
        second.headers()["x-llm-gateway-budget-warning"],
        "soft_limit_reached"
    );

    // $1.10 spent: hard limit.
    let third = gw
        .chat("sk-support", user_msg("smart", "summarize ticket 3"))
        .await;
    assert_eq!(third.status(), 402);
    assert_eq!(third.headers()["x-llm-gateway-error-source"], "budget");
    let body: Value = third.json().await.unwrap();
    assert_eq!(body["error"]["code"], "budget_exceeded");
    assert_eq!(body["error"]["type"], "insufficient_quota");
    assert_eq!(body["error"]["budget"]["limit_usd"], 0.6);
    assert!(
        body["error"]["budget"]["resets_at"]
            .as_str()
            .unwrap()
            .ends_with("-01T00:00:00+00:00")
    );
    let msg = body["error"]["message"].as_str().unwrap();
    assert!(
        msg.contains("support-bot") && msg.contains("not a provider outage"),
        "{msg}"
    );
    assert_eq!(
        m.bedrock_calls().await,
        2,
        "rejected before any provider call"
    );

    // Same providers, other key: healthy. Proves it is not an outage.
    assert_eq!(
        gw.chat("sk-search", user_msg("smart", "hello"))
            .await
            .status(),
        200
    );
    // Soft enforcement never blocks.
    for _ in 0..2 {
        let r = gw.chat("sk-soft", user_msg("smart", "x")).await;
        assert_eq!(r.status(), 200);
    }
    let r = gw.chat("sk-soft", user_msg("smart", "x")).await;
    assert_eq!(
        r.headers()["x-llm-gateway-budget-warning"],
        "budget_exhausted"
    );

    let logs = gw.wait_for_logs(4).await;
    let rejected = &logs[2];
    assert_eq!(rejected.status, 402);
    assert_eq!(rejected.error_source.as_deref(), Some("budget"));
    assert!(rejected.attempts.is_empty());
    assert_eq!(rejected.budget_limit_usd, Some(0.6));
    assert!((rejected.budget_spent_usd.unwrap() - 1.10).abs() < 1e-9);

    let metrics = gw.metrics().await;
    assert_eq!(
        metric_value(
            &metrics,
            "llm_gateway_budget_rejections_total",
            &[("key", "support-bot")]
        ),
        Some(1.0)
    );
    assert!(
        (metric_value(
            &metrics,
            "llm_gateway_budget_spent_usd",
            &[("key", "support-bot")]
        )
        .unwrap()
            - 1.10)
            .abs()
            < 1e-9
    );
    assert_eq!(
        metric_value(
            &metrics,
            "llm_gateway_budget_limit_usd",
            &[("key", "support-bot")]
        ),
        Some(0.6)
    );

    let usage: Value = gw
        .get("/admin/usage", None)
        .await
        .json()
        .await
        .unwrap_or(Value::Null);
    assert!(
        usage.get("keys").is_none(),
        "admin disabled without a token"
    );
}

// ------------------------------------------------------------ offline fixtures

fn scenario_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("scenarios/llm/provider-degradation")
}

fn read_logs(variant: &str) -> (Vec<Value>, Vec<AccessLogRecord>) {
    let raw = std::fs::read_to_string(
        scenario_dir()
            .join("fixtures")
            .join(variant)
            .join("logs.jsonl"),
    )
    .unwrap();
    let mut all = Vec::new();
    let mut access = Vec::new();
    for (i, line) in raw.lines().enumerate() {
        let v: Value =
            serde_json::from_str(line).unwrap_or_else(|e| panic!("{variant} line {}: {e}", i + 1));
        for field in ["ts", "source", "level", "message"] {
            assert!(
                v.get(field).is_some(),
                "{variant} line {} lacks '{field}'",
                i + 1
            );
        }
        if v.get("request_id").is_some() {
            // Gateway access-log lines must match the gateway's real schema.
            let rec: AccessLogRecord = serde_json::from_value(v.clone()).unwrap_or_else(|e| {
                panic!("{variant} line {} is not an AccessLogRecord: {e}", i + 1)
            });
            access.push(rec);
        }
        all.push(v);
    }
    (all, access)
}

#[test]
fn fixtures_are_complete_and_match_the_gateway_schema() {
    let yaml = std::fs::read_to_string(scenario_dir().join("scenario.yaml")).unwrap();
    assert!(yaml.contains("id: provider-degradation") && yaml.contains("consumers: [llm-gateway]"));
    let declared: BTreeSet<String> = yaml
        .lines()
        .filter_map(|l| l.trim().strip_prefix("- id: "))
        .map(str::to_owned)
        .collect();
    let on_disk: BTreeSet<String> = std::fs::read_dir(scenario_dir().join("fixtures"))
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(declared, on_disk);
    assert_eq!(declared.len(), 4);

    let mut categories = BTreeSet::new();
    for variant in &declared {
        let dir = scenario_dir().join("fixtures").join(variant);
        let expected: Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("expected.json")).unwrap())
                .unwrap();
        assert_eq!(expected["scenario"], "provider-degradation");
        assert_eq!(expected["variant"], variant.as_str());
        for k in [
            "root_cause_category",
            "root_cause_keywords",
            "affected_resources",
            "must_cite_evidence",
            "red_herrings",
            "remediation_keywords",
        ] {
            assert!(
                expected.get(k).is_some(),
                "{variant}/expected.json lacks {k}"
            );
        }
        categories.insert(expected["root_cause_category"].as_str().unwrap().to_owned());

        let metrics: Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("metrics.json")).unwrap())
                .unwrap();
        for s in metrics["series"].as_array().unwrap() {
            assert!(
                s["name"].as_str().unwrap().starts_with("llm_gateway_"),
                "series must be gateway metrics"
            );
            assert!(s["labels"].is_object());
            assert!(
                s["points"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .all(|p| p.as_array().is_some_and(|p| p.len() == 2))
            );
        }
        let (all, access) = read_logs(variant);
        assert!(access.len() >= 10, "{variant}: enough access-log evidence");
        assert!(
            all.len() > access.len(),
            "{variant}: includes non-gateway context lines"
        );
    }
    assert_eq!(
        categories.len(),
        4,
        "every variant has a distinct root cause"
    );
}

#[test]
fn fixtures_carry_the_distinguishing_signatures() {
    // bedrock-throttling: upstream 429s and an open breaker, but no gateway rate limiting.
    let (_, logs) = read_logs("bedrock-throttling");
    assert!(
        logs.iter()
            .flat_map(|l| &l.attempts)
            .any(|a| a.upstream_code.as_deref() == Some("ThrottlingException"))
    );
    assert!(
        logs.iter()
            .flat_map(|l| &l.attempts)
            .any(|a| a.outcome == "circuit_open")
    );
    assert!(
        logs.iter()
            .all(|l| l.error_source.as_deref() != Some("rate_limit"))
    );

    // latency-spike: no errors at all; TTFT jumps.
    let (_, logs) = read_logs("latency-spike");
    assert!(logs.iter().all(|l| l.status == 200));
    let max_ttft = logs.iter().filter_map(|l| l.ttft_ms).max().unwrap();
    let min_ttft = logs.iter().filter_map(|l| l.ttft_ms).min().unwrap();
    assert!(max_ttft > 10 * min_ttft);

    // model-deprecated: 404s for exactly one model id, never retried.
    let (_, logs) = read_logs("model-deprecated");
    let missing: BTreeSet<&str> = logs
        .iter()
        .flat_map(|l| &l.attempts)
        .filter(|a| a.outcome == "model_not_found")
        .map(|a| a.model.as_str())
        .collect();
    assert_eq!(missing.into_iter().collect::<Vec<_>>(), [LEGACY_BR]);
    assert!(logs.iter().all(|l| {
        l.attempts
            .iter()
            .filter(|a| a.outcome == "model_not_found")
            .count()
            <= 1
    }));

    // budget-exhausted: 402 from the budget, no upstream attempts; other keys fine.
    let (_, logs) = read_logs("budget-exhausted");
    let rejected: Vec<_> = logs.iter().filter(|l| l.status == 402).collect();
    assert!(!rejected.is_empty());
    assert!(
        rejected
            .iter()
            .all(|l| l.error_source.as_deref() == Some("budget") && l.attempts.is_empty())
    );
    assert!(
        logs.iter()
            .any(|l| l.key.as_deref() != Some("support-bot") && l.status == 200)
    );
    let last_ok = logs
        .iter()
        .rfind(|l| l.key.as_deref() == Some("support-bot") && l.status == 200)
        .unwrap();
    assert!(last_ok.budget_spent_usd.unwrap() >= last_ok.budget_limit_usd.unwrap());
    let sum: f64 = logs
        .iter()
        .filter(|l| l.key.as_deref() == Some("support-bot"))
        .map(|l| l.cost_usd)
        .sum();
    assert!(
        (sum - 3.3).abs() < 1e-6,
        "6 calls at $0.55 = cost of the fixture's 150k/25k-token calls"
    );
}
