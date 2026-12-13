//! End-to-end API tests: OpenAI-compatible surface, controls, admin, hot reload.

mod common;

use std::time::Duration;

use common::*;
use serde_json::{Value, json};
use wiremock::matchers::{body_partial_json, header, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

fn config(openai: &str, anthropic: &str, extra: &str) -> String {
    format!(
        r#"
        [server]
        admin_token = "admin-secret"

        [providers.openai]
        kind = "openai"
        base_url = "{openai}/v1"
        api_key = "sk-upstream"
        max_retries = 0

        [providers.anthropic]
        kind = "anthropic"
        base_url = "{anthropic}"
        api_key = "sk-ant-upstream"
        max_retries = 0

        [[models]]
        alias = "fast"
        targets = [{{ provider = "openai", model = "gpt-4.1-mini" }}]

        [[models]]
        alias = "smart"
        targets = [{{ provider = "anthropic", model = "claude-sonnet-5-5" }}]

        [pricing]
        "gpt-4.1-mini" = {{ input_per_mtok = 0.4, output_per_mtok = 1.6 }}
        "claude-sonnet-5-5" = {{ input_per_mtok = 2.0, output_per_mtok = 10.0 }}

        [[keys]]
        name = "team-a"
        team = "search"
        key = "sk-team-a"

        [[keys]]
        name = "team-b"
        key = "sk-team-b"
        allowed_models = ["fast"]
        rate_limit = {{ requests_per_minute = 2 }}

        {extra}
        "#
    )
}

async fn mocks() -> (MockServer, MockServer) {
    (MockServer::start().await, MockServer::start().await)
}

#[tokio::test]
async fn rejects_missing_or_unknown_key() {
    let (o, a) = mocks().await;
    let gw = TestGateway::start(&config(&o.uri(), &a.uri(), "")).await;
    let resp = gw.chat("sk-wrong", user_msg("fast", "hi")).await;
    assert_eq!(resp.status(), 401);
    assert_eq!(resp.headers()["x-llm-gateway-error-source"], "gateway");
    let body: Value = resp.json().await.unwrap();
    assert_eq!(body["error"]["code"], "invalid_api_key");
    let logs = gw.wait_for_logs(1).await;
    assert_eq!(logs[0].status, 401);
    assert_eq!(logs[0].error_code.as_deref(), Some("invalid_api_key"));
}

#[tokio::test]
async fn lists_only_models_the_key_may_use() {
    let (o, a) = mocks().await;
    let gw = TestGateway::start(&config(&o.uri(), &a.uri(), "")).await;
    let all: Value = gw
        .get("/v1/models", Some("sk-team-a"))
        .await
        .json()
        .await
        .unwrap();
    let ids: Vec<&str> = all["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["id"].as_str().unwrap())
        .collect();
    assert_eq!(ids, ["fast", "smart"]);
    let limited: Value = gw
        .get("/v1/models", Some("sk-team-b"))
        .await
        .json()
        .await
        .unwrap();
    assert_eq!(limited["data"].as_array().unwrap().len(), 1);
    assert_eq!(gw.get("/v1/models", None).await.status(), 401);
}

#[tokio::test]
async fn routes_alias_to_openai_compatible_provider() {
    let (o, a) = mocks().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(header("authorization", "Bearer sk-upstream"))
        .and(body_partial_json(
            json!({"model": "gpt-4.1-mini", "temperature": 0.0}),
        ))
        .respond_with(ResponseTemplate::new(200).set_body_json(openai_completion(
            "gpt-4.1-mini",
            "Hello!",
            1000,
            500,
        )))
        .expect(1)
        .mount(&o)
        .await;
    let gw = TestGateway::start(&config(&o.uri(), &a.uri(), "")).await;
    let resp = gw
        .chat("sk-team-a", json!({"model": "fast", "temperature": 0.0, "messages": [{"role": "user", "content": "hi"}]}))
        .await;
    assert_eq!(resp.status(), 200);
    assert_eq!(resp.headers()["x-llm-gateway-provider"], "openai");
    assert_eq!(resp.headers()["x-llm-gateway-model"], "gpt-4.1-mini");
    assert_eq!(resp.headers()["x-llm-gateway-cache"], "bypass");
    assert!(resp.headers().contains_key("x-request-id"));
    let body: Value = resp.json().await.unwrap();
    assert_eq!(body["object"], "chat.completion");
    assert_eq!(body["choices"][0]["message"]["content"], "Hello!");
    assert_eq!(body["usage"]["total_tokens"], 1500);

    let log = &gw.wait_for_logs(1).await[0];
    assert_eq!(log.key.as_deref(), Some("team-a"));
    assert_eq!(log.team.as_deref(), Some("search"));
    assert_eq!((log.input_tokens, log.output_tokens), (1000, 500));
    // 1000 * 0.4/1M + 500 * 1.6/1M
    assert!((log.cost_usd - 0.0012).abs() < 1e-12);

    let usage: Value = gw
        .get("/admin/usage", Some("admin-secret"))
        .await
        .json()
        .await
        .unwrap();
    let team_a = usage["keys"]
        .as_array()
        .unwrap()
        .iter()
        .find(|k| k["key"] == "team-a")
        .unwrap();
    assert_eq!(team_a["requests"], 1);
    assert!(
        (team_a["by_model"]["gpt-4.1-mini"]["cost_usd"]
            .as_f64()
            .unwrap()
            - 0.0012)
            .abs()
            < 1e-12
    );

    let m = gw.metrics().await;
    assert_eq!(
        metric_value(
            &m,
            "llm_gateway_tokens_total",
            &[("key", "team-a"), ("direction", "output")]
        ),
        Some(500.0)
    );
    assert_eq!(
        metric_value(
            &m,
            "llm_gateway_upstream_requests_total",
            &[("provider", "openai"), ("outcome", "success")]
        ),
        Some(1.0)
    );
}

#[tokio::test]
async fn streams_openai_sse_with_usage_chunk() {
    let (o, a) = mocks().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_partial_json(
            json!({"stream": true, "stream_options": {"include_usage": true}}),
        ))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(openai_sse("gpt-4.1-mini", &["Hel", "lo", "!"], 12, 3)),
        )
        .mount(&o)
        .await;
    let gw = TestGateway::start(&config(&o.uri(), &a.uri(), "")).await;
    let resp = gw
        .chat(
            "sk-team-a",
            json!({"model": "fast", "stream": true, "stream_options": {"include_usage": true},
                   "messages": [{"role": "user", "content": "hi"}]}),
        )
        .await;
    assert_eq!(resp.status(), 200);
    assert!(
        resp.headers()["content-type"]
            .to_str()
            .unwrap()
            .starts_with("text/event-stream")
    );
    let (payloads, done) = sse_payloads(&resp.text().await.unwrap());
    assert!(done, "stream terminated with [DONE]");
    assert_eq!(sse_text(&payloads), "Hello!");
    assert_eq!(payloads[0]["object"], "chat.completion.chunk");
    assert_eq!(payloads[0]["choices"][0]["delta"]["role"], "assistant");
    let fin = payloads
        .iter()
        .find(|p| p["choices"][0]["finish_reason"] == "stop");
    assert!(fin.is_some());
    assert_eq!(payloads.last().unwrap()["usage"]["total_tokens"], 15);

    let log = &gw.wait_for_logs(1).await[0];
    assert!(log.stream);
    assert!(log.ttft_ms.is_some());
    assert_eq!((log.input_tokens, log.output_tokens), (12, 3));
    let m = gw.metrics().await;
    assert!(
        metric_value(
            &m,
            "llm_gateway_time_to_first_token_seconds_count",
            &[("provider", "openai")]
        )
        .unwrap()
            >= 1.0
    );
}

#[tokio::test]
async fn anthropic_tool_calls_round_trip() {
    let (o, a) = mocks().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .and(header("x-api-key", "sk-ant-upstream"))
        .and(header("anthropic-version", "2023-06-01"))
        .and(body_partial_json(json!({
            "model": "claude-sonnet-5-5",
            "system": "Use tools.",
            "tools": [{"name": "get_weather", "input_schema": {"type": "object"}}],
            "tool_choice": {"type": "auto"}
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-sonnet-5-5",
            "content": [
                {"type": "text", "text": "Checking the weather."},
                {"type": "tool_use", "id": "toolu_01", "name": "get_weather", "input": {"city": "Paris"}}
            ],
            "stop_reason": "tool_use", "usage": {"input_tokens": 50, "output_tokens": 20}
        })))
        .mount(&a)
        .await;
    let gw = TestGateway::start(&config(&o.uri(), &a.uri(), "")).await;
    let resp = gw
        .chat(
            "sk-team-a",
            json!({
                "model": "smart",
                "messages": [{"role": "system", "content": "Use tools."}, {"role": "user", "content": "Weather in Paris?"}],
                "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}],
                "tool_choice": "auto"
            }),
        )
        .await;
    assert_eq!(resp.status(), 200);
    let body: Value = resp.json().await.unwrap();
    let choice = &body["choices"][0];
    assert_eq!(choice["finish_reason"], "tool_calls");
    assert_eq!(choice["message"]["tool_calls"][0]["id"], "toolu_01");
    assert_eq!(
        choice["message"]["tool_calls"][0]["function"]["name"],
        "get_weather"
    );
    let args: Value = serde_json::from_str(
        choice["message"]["tool_calls"][0]["function"]["arguments"]
            .as_str()
            .unwrap(),
    )
    .unwrap();
    assert_eq!(args, json!({"city": "Paris"}));
}

#[tokio::test]
async fn anthropic_stream_translated_to_openai_chunks() {
    let (o, a) = mocks().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .and(body_partial_json(
            json!({"stream": true, "max_tokens": 4096}),
        ))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(anthropic_sse("claude-sonnet-5-5", &["Bon", "jour"], 30, 7)),
        )
        .mount(&a)
        .await;
    let gw = TestGateway::start(&config(&o.uri(), &a.uri(), "")).await;
    let resp = gw
        .chat("sk-team-a", json!({"model": "smart", "stream": true, "messages": [{"role": "user", "content": "hi"}]}))
        .await;
    let (payloads, done) = sse_payloads(&resp.text().await.unwrap());
    assert!(done);
    assert_eq!(sse_text(&payloads), "Bonjour");
    assert!(
        payloads.iter().all(|p| p.get("usage").is_none()),
        "usage chunk only when requested"
    );
    let log = &gw.wait_for_logs(1).await[0];
    assert_eq!((log.input_tokens, log.output_tokens), (30, 7));
    assert!((log.cost_usd - (30.0 * 2.0 + 7.0 * 10.0) / 1e6).abs() < 1e-12);
}

#[tokio::test]
async fn exact_match_cache_serves_repeat_requests() {
    let (o, a) = mocks().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(openai_completion(
            "gpt-4.1-mini",
            "cached?",
            10,
            10,
        )))
        .expect(1)
        .mount(&o)
        .await;
    let gw = TestGateway::start(&config(
        &o.uri(),
        &a.uri(),
        "[cache]\nenabled = true\nttl_secs = 60",
    ))
    .await;
    let first = gw.chat("sk-team-a", user_msg("fast", "same prompt")).await;
    assert_eq!(first.headers()["x-llm-gateway-cache"], "miss");
    let second = gw.chat("sk-team-a", user_msg("fast", "same prompt")).await;
    assert_eq!(second.headers()["x-llm-gateway-cache"], "hit");
    let body: Value = second.json().await.unwrap();
    assert_eq!(body["choices"][0]["message"]["content"], "cached?");
    let m = gw.metrics().await;
    assert_eq!(
        metric_value(&m, "llm_gateway_cache_requests_total", &[("result", "hit")]),
        Some(1.0)
    );
    assert_eq!(
        metric_value(
            &m,
            "llm_gateway_cache_requests_total",
            &[("result", "miss")]
        ),
        Some(1.0)
    );
    // Cache hits cost nothing.
    let logs = gw.wait_for_logs(2).await;
    assert_eq!(logs[1].cache, "hit");
    assert_eq!(logs[1].cost_usd, 0.0);
}

#[tokio::test]
async fn rate_limit_returns_429_with_retry_after() {
    let (o, a) = mocks().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_json(openai_completion(
            "gpt-4.1-mini",
            "ok",
            1,
            1,
        )))
        .mount(&o)
        .await;
    let gw = TestGateway::start(&config(&o.uri(), &a.uri(), "")).await;
    for _ in 0..2 {
        assert_eq!(
            gw.chat("sk-team-b", user_msg("fast", "hi")).await.status(),
            200
        );
    }
    let resp = gw.chat("sk-team-b", user_msg("fast", "hi")).await;
    assert_eq!(resp.status(), 429);
    assert_eq!(resp.headers()["x-llm-gateway-error-source"], "rate_limit");
    assert!(
        resp.headers()["retry-after"]
            .to_str()
            .unwrap()
            .parse::<u64>()
            .unwrap()
            >= 1
    );
    let body: Value = resp.json().await.unwrap();
    assert_eq!(body["error"]["code"], "rate_limit_exceeded");
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("not a provider outage")
    );
    // Other keys are unaffected.
    assert_eq!(
        gw.chat("sk-team-a", user_msg("fast", "hi")).await.status(),
        200
    );
}

#[tokio::test]
async fn pii_is_redacted_before_leaving_the_gateway() {
    let (o, a) = mocks().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_json(openai_completion(
            "gpt-4.1-mini",
            "ok",
            1,
            1,
        )))
        .mount(&o)
        .await;
    let gw = TestGateway::start(&config(&o.uri(), &a.uri(), "[redaction]\nenabled = true")).await;
    let resp = gw
        .chat(
            "sk-team-a",
            user_msg(
                "fast",
                "Email jane@example.com about card 4111-1111-1111-1111",
            ),
        )
        .await;
    assert_eq!(resp.status(), 200);
    let received = o.received_requests().await.unwrap();
    let sent = String::from_utf8_lossy(&received[0].body);
    assert!(
        !sent.contains("jane@example.com") && !sent.contains("4111"),
        "leaked: {sent}"
    );
    assert!(sent.contains("[REDACTED_EMAIL]") && sent.contains("[REDACTED_CARD]"));
    assert_eq!(gw.wait_for_logs(1).await[0].redactions, 2);
    let m = gw.metrics().await;
    assert_eq!(
        metric_value(&m, "llm_gateway_redactions_total", &[("rule", "email")]),
        Some(1.0)
    );
}

#[tokio::test]
async fn request_validation_errors() {
    let (o, a) = mocks().await;
    let gw = TestGateway::start(&config(&o.uri(), &a.uri(), "")).await;
    let unknown = gw.chat("sk-team-a", user_msg("gpt-17", "hi")).await;
    assert_eq!(unknown.status(), 404);
    assert_eq!(
        unknown.json::<Value>().await.unwrap()["error"]["code"],
        "model_not_found"
    );
    let forbidden = gw.chat("sk-team-b", user_msg("smart", "hi")).await;
    assert_eq!(forbidden.status(), 403);
    let bad = gw
        .chat("sk-team-a", json!({"model": "fast", "messages": []}))
        .await;
    assert_eq!(bad.status(), 400);
    assert_eq!(
        bad.json::<Value>().await.unwrap()["error"]["type"],
        "invalid_request_error"
    );
    let not_json = gw
        .http
        .post(gw.url("/v1/chat/completions"))
        .bearer_auth("sk-team-a")
        .body("{nope")
        .send()
        .await
        .unwrap();
    assert_eq!(not_json.status(), 400);
}

#[tokio::test]
async fn upstream_400_is_passed_through_without_fallback() {
    let (o, a) = mocks().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(400).set_body_json(openai_error(
            "context_length_exceeded",
            "maximum context length is 128000 tokens",
        )))
        .expect(1)
        .mount(&o)
        .await;
    let gw = TestGateway::start(&config(&o.uri(), &a.uri(), "")).await;
    let resp = gw.chat("sk-team-a", user_msg("fast", "huge")).await;
    assert_eq!(resp.status(), 400);
    let body: Value = resp.json().await.unwrap();
    assert_eq!(body["error"]["code"], "upstream_rejected_request");
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("maximum context length")
    );
}

#[tokio::test]
async fn admin_endpoints_require_token() {
    let (o, a) = mocks().await;
    let gw = TestGateway::start(&config(&o.uri(), &a.uri(), "")).await;
    assert_eq!(gw.get("/admin/usage", None).await.status(), 403);
    assert_eq!(
        gw.get("/admin/usage", Some("sk-team-a")).await.status(),
        403
    );
    let providers: Value = gw
        .get("/admin/providers", Some("admin-secret"))
        .await
        .json()
        .await
        .unwrap();
    assert_eq!(providers["providers"][0]["breaker"], "closed");
    assert_eq!(providers["models"].as_array().unwrap().len(), 2);
    assert_eq!(gw.get("/healthz", None).await.status(), 200);
}

async fn models(gw: &TestGateway) -> Vec<String> {
    let v: Value = gw
        .get("/v1/models", Some("sk-team-a"))
        .await
        .json()
        .await
        .unwrap();
    v["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["id"].as_str().unwrap().to_owned())
        .collect()
}

#[tokio::test]
async fn config_hot_reload_applies_valid_and_rejects_invalid_changes() {
    let (o, a) = mocks().await;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("gateway.toml");
    let base = config(&o.uri(), &a.uri(), "");
    std::fs::write(&path, &base).unwrap();

    let cfg = llm_gateway::Config::load(&path).unwrap();
    let gw = TestGateway::start_with(llm_gateway::AppState::builder(cfg).config_path(path.clone()))
        .await;
    let _watcher = llm_gateway::reload::spawn_watcher(gw.state.clone(), path.clone()).unwrap();

    assert_eq!(models(&gw).await, ["fast", "smart"]);

    // A valid change adds an alias without a restart.
    let added = format!(
        "{base}\n[[models]]\nalias = \"cheap\"\ntargets = [{{ provider = \"openai\", model = \"gpt-4.1-nano\" }}]\n"
    );
    tokio::time::sleep(Duration::from_millis(100)).await;
    std::fs::write(&path, &added).unwrap();
    let mut seen = false;
    for _ in 0..100 {
        if models(&gw).await.contains(&"cheap".to_owned()) {
            seen = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert!(seen, "watcher applied the new alias");

    // An invalid change is rejected; the previous config keeps serving.
    std::fs::write(&path, "this is = [not valid").unwrap();
    tokio::time::sleep(Duration::from_millis(800)).await;
    assert!(models(&gw).await.contains(&"cheap".to_owned()));
    let m = gw.metrics().await;
    assert!(
        metric_value(
            &m,
            "llm_gateway_config_reloads_total",
            &[("result", "error")]
        )
        .unwrap_or(0.0)
            >= 1.0
    );
    assert!(
        metric_value(
            &m,
            "llm_gateway_config_reloads_total",
            &[("result", "success")]
        )
        .unwrap_or(0.0)
            >= 1.0
    );

    // The admin endpoint reloads on demand too (and reports the parse error).
    let resp = gw
        .http
        .post(gw.url("/admin/reload"))
        .bearer_auth("admin-secret")
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 422);
}
