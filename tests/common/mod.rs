//! Shared integration-test harness: spins up a real gateway on an ephemeral
//! port against wiremock providers. No network access, no AWS, no real LLMs.
#![allow(dead_code)]

use std::net::SocketAddr;
use std::sync::Arc;

use async_trait::async_trait;
use llm_gateway::config::{ProviderConfig, ProviderKind};
use llm_gateway::providers::bedrock::BedrockProvider;
use llm_gateway::providers::{DefaultProviderFactory, DynProvider, ProviderFactory};
use llm_gateway::telemetry::access_log::{AccessLogRecord, MemorySink};
use llm_gateway::{AppState, Config};
use serde_json::{Value, json};
use tokio::sync::oneshot;

/// Builds real providers, except Bedrock which gets static test credentials,
/// no SDK retries and the mock endpoint from `endpoint_url`.
#[derive(Default)]
pub struct TestProviderFactory {
    default: DefaultProviderFactory,
}

pub fn bedrock_client(endpoint: &str) -> aws_sdk_bedrockruntime::Client {
    use aws_sdk_bedrockruntime::config::{
        BehaviorVersion, Credentials, Region, retry::RetryConfig,
    };
    let conf = aws_sdk_bedrockruntime::Config::builder()
        .behavior_version(BehaviorVersion::latest())
        .region(Region::new("us-east-1"))
        .endpoint_url(endpoint)
        .credentials_provider(Credentials::new(
            "AKIDEXAMPLE",
            "secret",
            None,
            None,
            "test",
        ))
        .retry_config(RetryConfig::disabled())
        .build();
    aws_sdk_bedrockruntime::Client::from_conf(conf)
}

#[async_trait]
impl ProviderFactory for TestProviderFactory {
    async fn build(&self, name: &str, cfg: &ProviderConfig) -> anyhow::Result<DynProvider> {
        match &cfg.kind {
            ProviderKind::Bedrock { endpoint_url, .. } => {
                let endpoint = endpoint_url
                    .as_deref()
                    .expect("tests must set endpoint_url for bedrock");
                Ok(Arc::new(BedrockProvider::from_client(
                    name,
                    bedrock_client(endpoint),
                )))
            }
            _ => self.default.build(name, cfg).await,
        }
    }
}

pub struct TestGateway {
    pub addr: SocketAddr,
    pub state: AppState,
    pub logs: MemorySink,
    pub http: reqwest::Client,
    _shutdown: oneshot::Sender<()>,
}

impl TestGateway {
    pub async fn start(config: &str) -> Self {
        let cfg = Config::from_toml_str(config).expect("valid test config");
        let builder = AppState::builder(cfg);
        Self::start_with(builder).await
    }

    pub async fn start_with(builder: llm_gateway::state::AppStateBuilder) -> Self {
        let logs = MemorySink::default();
        let state = builder
            .provider_factory(Arc::new(TestProviderFactory::default()))
            .access_log(Arc::new(logs.clone()))
            .build()
            .await
            .expect("gateway state builds");
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (tx, rx) = oneshot::channel::<()>();
        let st = state.clone();
        tokio::spawn(async move {
            llm_gateway::serve(listener, st, async {
                let _ = rx.await;
            })
            .await
            .unwrap();
        });
        Self {
            addr,
            state,
            logs,
            http: reqwest::Client::new(),
            _shutdown: tx,
        }
    }

    pub fn url(&self, path: &str) -> String {
        format!("http://{}{}", self.addr, path)
    }

    pub async fn chat(&self, key: &str, body: Value) -> reqwest::Response {
        self.http
            .post(self.url("/v1/chat/completions"))
            .bearer_auth(key)
            .json(&body)
            .send()
            .await
            .unwrap()
    }

    pub async fn get(&self, path: &str, token: Option<&str>) -> reqwest::Response {
        let mut req = self.http.get(self.url(path));
        if let Some(t) = token {
            req = req.bearer_auth(t);
        }
        req.send().await.unwrap()
    }

    pub async fn metrics(&self) -> String {
        self.get("/metrics", None).await.text().await.unwrap()
    }

    /// Access-log records, waiting briefly for stream finalizers to run.
    pub async fn wait_for_logs(&self, n: usize) -> Vec<AccessLogRecord> {
        for _ in 0..100 {
            let records = self.logs.records();
            if records.len() >= n {
                return records;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        panic!(
            "expected {n} access log records, got {:?}",
            self.logs.records()
        );
    }
}

/// Value of a Prometheus sample whose line starts with `prefix` (name + labels).
pub fn metric_value(metrics: &str, name: &str, labels: &[(&str, &str)]) -> Option<f64> {
    metrics
        .lines()
        .filter(|l| !l.starts_with('#'))
        .filter(|l| l.starts_with(name) && l[name.len()..].starts_with(['{', ' ']))
        .find(|l| {
            labels
                .iter()
                .all(|(k, v)| l.contains(&format!("{k}=\"{v}\"")))
        })
        .and_then(|l| l.rsplit(' ').next())
        .and_then(|v| v.parse().ok())
}

pub fn user_msg(model: &str, text: &str) -> Value {
    json!({"model": model, "messages": [{"role": "user", "content": text}]})
}

// ---- provider response fixtures (real API shapes) -----------------------------

pub fn openai_completion(model: &str, text: &str, prompt: u64, completion: u64) -> Value {
    json!({
        "id": "chatcmpl-abc123",
        "object": "chat.completion",
        "created": 1765360000,
        "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion}
    })
}

pub fn openai_sse(model: &str, parts: &[&str], prompt: u64, completion: u64) -> String {
    let mut out = String::new();
    for (i, p) in parts.iter().enumerate() {
        let delta = if i == 0 {
            json!({"role": "assistant", "content": p})
        } else {
            json!({"content": p})
        };
        let chunk = json!({"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 1, "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": null}]});
        out.push_str(&format!("data: {chunk}\n\n"));
    }
    let fin = json!({"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 1, "model": model,
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]});
    let usage = json!({"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 1, "model": model, "choices": [],
        "usage": {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion}});
    out.push_str(&format!("data: {fin}\n\ndata: {usage}\n\ndata: [DONE]\n\n"));
    out
}

pub fn openai_error(code: &str, message: &str) -> Value {
    json!({"error": {"message": message, "type": "invalid_request_error", "param": null, "code": code}})
}

pub fn anthropic_message(model: &str, text: &str, input: u64, output: u64) -> Value {
    json!({
        "id": "msg_01XFDUDYJgAACzvnptvVoYEL",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": [{"type": "text", "text": text}],
        "stop_reason": "end_turn",
        "stop_sequence": null,
        "usage": {"input_tokens": input, "output_tokens": output}
    })
}

pub fn anthropic_sse(model: &str, parts: &[&str], input: u64, output: u64) -> String {
    let mut events = vec![
        (
            "message_start",
            json!({"type": "message_start", "message": {"id": "msg_1", "type": "message", "role": "assistant",
            "model": model, "content": [], "stop_reason": null, "usage": {"input_tokens": input, "output_tokens": 1}}}),
        ),
        (
            "content_block_start",
            json!({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
        ),
        ("ping", json!({"type": "ping"})),
    ];
    for p in parts {
        events.push(("content_block_delta", json!({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": p}})));
    }
    events.push((
        "content_block_stop",
        json!({"type": "content_block_stop", "index": 0}),
    ));
    events.push(("message_delta", json!({"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": null}, "usage": {"output_tokens": output}})));
    events.push(("message_stop", json!({"type": "message_stop"})));
    events
        .into_iter()
        .map(|(e, d)| format!("event: {e}\ndata: {d}\n\n"))
        .collect()
}

pub fn anthropic_error(kind: &str, message: &str) -> Value {
    json!({"type": "error", "error": {"type": kind, "message": message}})
}

pub fn bedrock_converse(text: &str, input: u64, output: u64) -> Value {
    json!({
        "output": {"message": {"role": "assistant", "content": [{"text": text}]}},
        "stopReason": "end_turn",
        "usage": {"inputTokens": input, "outputTokens": output, "totalTokens": input + output},
        "metrics": {"latencyMs": 120}
    })
}

/// Bedrock restJson1 error response (as returned by the real service).
pub fn bedrock_error(status: u16, error_type: &str, message: &str) -> wiremock::ResponseTemplate {
    wiremock::ResponseTemplate::new(status)
        .insert_header(
            "x-amzn-ErrorType",
            format!("{error_type}:http://internal.amazon.com/coral/com.amazon.bedrock/"),
        )
        .insert_header("x-amzn-RequestId", "8b1c6f3e-0000-4000-8000-000000000000")
        .insert_header("content-type", "application/json")
        .set_body_json(json!({"message": message}))
}

/// Encode Bedrock ConverseStream events in the AWS event-stream binary framing.
pub fn bedrock_event_stream(events: &[(&str, Value)]) -> Vec<u8> {
    use aws_smithy_types::event_stream::{Header, HeaderValue, Message};
    let mut buf = Vec::new();
    for (kind, payload) in events {
        let (msg_type, type_header) = if kind.ends_with("Exception") {
            ("exception", ":exception-type")
        } else {
            ("event", ":event-type")
        };
        let msg = Message::new(serde_json::to_vec(payload).unwrap())
            .add_header(Header::new(
                ":message-type",
                HeaderValue::String(msg_type.into()),
            ))
            .add_header(Header::new(
                type_header,
                HeaderValue::String((*kind).to_owned().into()),
            ))
            .add_header(Header::new(
                ":content-type",
                HeaderValue::String("application/json".into()),
            ));
        aws_smithy_eventstream::frame::write_message_to(&msg, &mut buf).unwrap();
    }
    buf
}

pub fn bedrock_stream_response(events: &[(&str, Value)]) -> wiremock::ResponseTemplate {
    wiremock::ResponseTemplate::new(200)
        .insert_header("content-type", "application/vnd.amazon.eventstream")
        .set_body_raw(
            bedrock_event_stream(events),
            "application/vnd.amazon.eventstream",
        )
}

/// Parse an SSE response body into JSON `data:` payloads (stopping at `[DONE]`).
pub fn sse_payloads(body: &str) -> (Vec<Value>, bool) {
    let mut out = Vec::new();
    let mut done = false;
    for line in body.lines() {
        if let Some(data) = line.strip_prefix("data: ") {
            if data == "[DONE]" {
                done = true;
            } else {
                out.push(serde_json::from_str(data).unwrap());
            }
        }
    }
    (out, done)
}

pub fn sse_text(payloads: &[Value]) -> String {
    payloads
        .iter()
        .filter_map(|p| p["choices"][0]["delta"]["content"].as_str())
        .collect()
}
