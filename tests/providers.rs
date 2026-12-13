//! Provider adapters against mock HTTP servers speaking the real wire formats.
//! Bedrock tests drive the real AWS SDK (SigV4, restJson1, event-stream framing)
//! against wiremock — no AWS account involved.

mod common;

use std::collections::BTreeMap;

use common::*;
use futures::StreamExt;
use llm_gateway::canonical::{
    ChatRequest, FinishReason, Message, StreamAccumulator, StreamEvent, ToolChoice, ToolDefinition,
    Usage,
};
use llm_gateway::error::ProviderErrorKind;
use llm_gateway::providers::Provider;
use llm_gateway::providers::anthropic::AnthropicProvider;
use llm_gateway::providers::bedrock::BedrockProvider;
use llm_gateway::providers::openai_compat::OpenAiCompatProvider;
use serde_json::json;
use wiremock::matchers::{body_partial_json, header_exists, method, path, path_regex};
use wiremock::{Mock, MockServer, ResponseTemplate};

fn req(text: &str) -> ChatRequest {
    ChatRequest::new(
        "alias",
        vec![Message::system("be brief"), Message::user(text)],
    )
}

async fn collect(
    p: &dyn Provider,
    model: &str,
    r: &ChatRequest,
) -> (Vec<StreamEvent>, Option<llm_gateway::error::ProviderError>) {
    let mut s = p.chat_stream(model, r).await.unwrap();
    let mut events = Vec::new();
    while let Some(item) = s.next().await {
        match item {
            Ok(e) => events.push(e),
            Err(e) => return (events, Some(e)),
        }
    }
    (events, None)
}

#[tokio::test]
async fn bedrock_converse_through_real_sdk() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path_regex(r"^/model/.+/converse$"))
        .and(header_exists("authorization")) // SigV4 signed
        .and(body_partial_json(json!({
            "system": [{"text": "be brief"}],
            "messages": [{"role": "user", "content": [{"text": "hello"}]}],
            "inferenceConfig": {"maxTokens": 64}
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(bedrock_converse("Hi there", 11, 4)))
        .expect(1)
        .mount(&server)
        .await;
    let p = BedrockProvider::from_client("bedrock", bedrock_client(&server.uri()));
    let mut r = req("hello");
    r.max_tokens = Some(64);
    let resp = p
        .chat("global.anthropic.claude-haiku-5-5", &r)
        .await
        .unwrap();
    assert_eq!(resp.content.as_deref(), Some("Hi there"));
    assert_eq!(resp.usage, Usage::new(11, 4));
    assert_eq!(resp.finish_reason, FinishReason::Stop);
    assert_eq!(resp.model, "global.anthropic.claude-haiku-5-5");
    assert_eq!(p.system(), "aws.bedrock");
}

#[tokio::test]
async fn bedrock_tool_use_request_and_response() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path_regex(r"/converse$"))
        .and(body_partial_json(json!({
            "toolConfig": {"tools": [{"toolSpec": {"name": "get_weather", "inputSchema": {"json": {"type": "object"}}}}],
                           "toolChoice": {"any": {}}}
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "output": {"message": {"role": "assistant", "content": [
                {"toolUse": {"toolUseId": "tooluse_1", "name": "get_weather", "input": {"city": "Oslo"}}}
            ]}},
            "stopReason": "tool_use",
            "usage": {"inputTokens": 20, "outputTokens": 9, "totalTokens": 29},
            "metrics": {"latencyMs": 80}
        })))
        .mount(&server)
        .await;
    let p = BedrockProvider::from_client("bedrock", bedrock_client(&server.uri()));
    let mut r = req("weather?");
    r.tools = vec![ToolDefinition {
        name: "get_weather".into(),
        description: None,
        parameters: json!({"type": "object"}),
    }];
    r.tool_choice = Some(ToolChoice::Required);
    let resp = p.chat("m", &r).await.unwrap();
    assert_eq!(resp.finish_reason, FinishReason::ToolCalls);
    assert_eq!(resp.tool_calls[0].id, "tooluse_1");
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&resp.tool_calls[0].arguments).unwrap(),
        json!({"city": "Oslo"})
    );
}

#[tokio::test]
async fn bedrock_errors_are_classified() {
    let cases = [
        (
            429,
            "ThrottlingException",
            "Too many requests, please wait before trying again.",
            ProviderErrorKind::RateLimited,
        ),
        (
            503,
            "ServiceUnavailableException",
            "Service is temporarily unavailable.",
            ProviderErrorKind::Overloaded,
        ),
        (
            400,
            "ValidationException",
            "The provided model identifier is invalid.",
            ProviderErrorKind::ModelNotFound,
        ),
        (
            404,
            "ResourceNotFoundException",
            "This model version has reached the end of its life.",
            ProviderErrorKind::ModelNotFound,
        ),
        (
            400,
            "ValidationException",
            "messages.0.content: must not be empty",
            ProviderErrorKind::InvalidRequest,
        ),
        (
            403,
            "AccessDeniedException",
            "You don't have access to the model with the specified model ID.",
            ProviderErrorKind::Authentication,
        ),
    ];
    for (status, code, message, expected) in cases {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(bedrock_error(status, code, message))
            .mount(&server)
            .await;
        let p = BedrockProvider::from_client("bedrock", bedrock_client(&server.uri()));
        let err = p.chat("m", &req("x")).await.unwrap_err();
        assert_eq!(err.kind, expected, "{code}: {err}");
        assert_eq!(err.upstream_code.as_deref(), Some(code));
        assert_eq!(err.status, Some(status));
        assert_eq!(err.message, message);
    }
}

#[tokio::test]
async fn bedrock_converse_stream_with_event_stream_framing() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path_regex(r"^/model/.+/converse-stream$"))
        .respond_with(bedrock_stream_response(&[
            ("messageStart", json!({"role": "assistant"})),
            ("contentBlockDelta", json!({"contentBlockIndex": 0, "delta": {"text": "Let me "}})),
            ("contentBlockDelta", json!({"contentBlockIndex": 0, "delta": {"text": "check."}})),
            ("contentBlockStop", json!({"contentBlockIndex": 0})),
            ("contentBlockStart", json!({"contentBlockIndex": 1, "start": {"toolUse": {"toolUseId": "t1", "name": "lookup"}}})),
            ("contentBlockDelta", json!({"contentBlockIndex": 1, "delta": {"toolUse": {"input": "{\"q\":"}}})),
            ("contentBlockDelta", json!({"contentBlockIndex": 1, "delta": {"toolUse": {"input": "\"rust\"}"}}})),
            ("contentBlockStop", json!({"contentBlockIndex": 1})),
            ("messageStop", json!({"stopReason": "tool_use"})),
            ("metadata", json!({"usage": {"inputTokens": 25, "outputTokens": 12, "totalTokens": 37}, "metrics": {"latencyMs": 300}})),
        ]))
        .mount(&server)
        .await;
    let p = BedrockProvider::from_client("bedrock", bedrock_client(&server.uri()));
    let (events, err) = collect(&p, "m", &req("hi")).await;
    assert!(err.is_none(), "{err:?}");
    let mut acc = StreamAccumulator::default();
    events.iter().for_each(|e| acc.push(e));
    let resp = acc.into_response("id".into(), "m".into());
    assert_eq!(resp.content.as_deref(), Some("Let me check."));
    assert_eq!(resp.tool_calls[0].name, "lookup");
    assert_eq!(resp.tool_calls[0].arguments, "{\"q\":\"rust\"}");
    assert_eq!(resp.finish_reason, FinishReason::ToolCalls);
    assert_eq!(resp.usage, Usage::new(25, 12));
}

#[tokio::test]
async fn bedrock_mid_stream_throttling_exception() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(bedrock_stream_response(&[
            ("messageStart", json!({"role": "assistant"})),
            (
                "throttlingException",
                json!({"message": "Too many tokens, please wait before trying again."}),
            ),
        ]))
        .mount(&server)
        .await;
    let p = BedrockProvider::from_client("bedrock", bedrock_client(&server.uri()));
    let (events, err) = collect(&p, "m", &req("hi")).await;
    assert!(events.is_empty());
    let err = err.expect("stream error");
    assert_eq!(
        err.kind,
        ProviderErrorKind::RateLimited,
        "{err} {:?}",
        err.upstream_code
    );
}

#[tokio::test]
async fn openai_compat_error_mapping_and_headers() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(404).set_body_json(openai_error(
            "model_not_found",
            "The model `gpt-3.5-turbo-0301` has been deprecated",
        )))
        .mount(&server)
        .await;
    let p = OpenAiCompatProvider::new(
        "openai",
        &format!("{}/v1", server.uri()),
        Some("sk".into()),
        &BTreeMap::from([("OpenAI-Organization".to_owned(), "org-test".to_owned())]),
        reqwest::Client::new(),
    )
    .unwrap();
    let err = p.chat("gpt-3.5-turbo-0301", &req("x")).await.unwrap_err();
    assert_eq!(err.kind, ProviderErrorKind::ModelNotFound);
    assert_eq!(err.upstream_code.as_deref(), Some("model_not_found"));
    let received = server.received_requests().await.unwrap();
    assert_eq!(received[0].headers["openai-organization"], "org-test");
}

#[tokio::test]
async fn openai_compat_rate_limit_carries_retry_after() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(
            ResponseTemplate::new(429)
                .insert_header("retry-after", "3")
                .set_body_json(openai_error("rate_limit_exceeded", "slow down")),
        )
        .mount(&server)
        .await;
    let p = OpenAiCompatProvider::new(
        "vllm",
        &server.uri(),
        None,
        &BTreeMap::new(),
        reqwest::Client::new(),
    )
    .unwrap();
    let err = p.chat("m", &req("x")).await.unwrap_err();
    assert_eq!(err.kind, ProviderErrorKind::RateLimited);
    assert_eq!(err.retry_after, Some(std::time::Duration::from_secs(3)));
}

#[tokio::test]
async fn anthropic_overloaded_and_stream_error_event() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(body_partial_json(json!({"stream": true})))
        .respond_with(ResponseTemplate::new(200).insert_header("content-type", "text/event-stream").set_body_string(
            "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":3,\"output_tokens\":1}}}\n\n\
             event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"overloaded_error\",\"message\":\"Overloaded\"}}\n\n",
        ))
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .respond_with(
            ResponseTemplate::new(529)
                .set_body_json(anthropic_error("overloaded_error", "Overloaded")),
        )
        .mount(&server)
        .await;
    let p = AnthropicProvider::new(
        "anthropic",
        &server.uri(),
        Some("k".into()),
        "2023-06-01",
        1024,
        reqwest::Client::new(),
    );
    let err = p.chat("claude-haiku-5-5", &req("x")).await.unwrap_err();
    assert_eq!(err.kind, ProviderErrorKind::Overloaded);
    assert_eq!(err.status, Some(529));

    let (events, err) = collect(&p, "claude-haiku-5-5", &req("x")).await;
    assert!(events.is_empty());
    assert_eq!(err.unwrap().kind, ProviderErrorKind::Overloaded);
}
