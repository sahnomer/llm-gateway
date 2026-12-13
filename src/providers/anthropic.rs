//! Anthropic Messages API provider (`POST /v1/messages`, incl. SSE streaming).

use std::collections::HashMap;

use async_trait::async_trait;
use futures::StreamExt;
use reqwest::header::{HeaderMap, HeaderValue};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::sse::decode_stream;
use super::{Provider, read_error_body, transport_error};
use crate::canonical::{
    ChatRequest, ChatResponse, ChatStream, FinishReason, Role, StreamEvent, ToolCall, ToolChoice,
    Usage,
};
use crate::error::{ProviderError, ProviderErrorKind, parse_retry_after};

/// API versions from this date on reject `temperature` / `top_p`.
const SAMPLING_REMOVED_VERSION: &str = "2026-10-21";

pub struct AnthropicProvider {
    name: String,
    endpoint: String,
    headers: HeaderMap,
    default_max_tokens: u32,
    send_sampling_params: bool,
    http: reqwest::Client,
}

impl AnthropicProvider {
    pub fn new(
        name: &str,
        base_url: &str,
        api_key: Option<String>,
        api_version: &str,
        default_max_tokens: u32,
        http: reqwest::Client,
    ) -> Self {
        let mut headers = HeaderMap::new();
        if let Some(key) = api_key.and_then(|k| HeaderValue::from_str(&k).ok()) {
            let mut key = key;
            key.set_sensitive(true);
            headers.insert("x-api-key", key);
        }
        if let Ok(v) = HeaderValue::from_str(api_version) {
            headers.insert("anthropic-version", v);
        }
        Self {
            name: name.to_owned(),
            endpoint: format!("{}/v1/messages", base_url.trim_end_matches('/')),
            headers,
            default_max_tokens,
            // ISO dates compare correctly as strings.
            send_sampling_params: api_version < SAMPLING_REMOVED_VERSION,
            http,
        }
    }

    async fn send(
        &self,
        model: &str,
        req: &ChatRequest,
        stream: bool,
    ) -> Result<reqwest::Response, ProviderError> {
        let body = to_messages_request(
            model,
            req,
            self.default_max_tokens,
            stream,
            self.send_sampling_params,
        );
        let resp = self
            .http
            .post(&self.endpoint)
            .headers(self.headers.clone())
            .json(&body)
            .send()
            .await
            .map_err(|e| transport_error(&self.name, &e))?;
        if resp.status().is_success() {
            return Ok(resp);
        }
        let status = resp.status().as_u16();
        let retry_after = parse_retry_after(resp.headers());
        let text = read_error_body(resp).await;
        let (code, message) = match serde_json::from_str::<ErrorEnvelope>(&text) {
            Ok(env) => (Some(env.error.kind), env.error.message),
            Err(_) => (None, text),
        };
        Err(ProviderError::from_http(
            &self.name,
            status,
            code,
            message,
            retry_after,
        ))
    }
}

// ---- wire types ---------------------------------------------------------------

#[derive(Debug, Serialize)]
pub(crate) struct MessagesRequest {
    model: String,
    max_tokens: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    system: Option<String>,
    messages: Vec<AnthropicMessage>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    tools: Vec<AnthropicTool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_choice: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_p: Option<f32>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    stop_sequences: Vec<String>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    stream: bool,
}

#[derive(Debug, Serialize)]
struct AnthropicMessage {
    role: &'static str,
    content: Vec<Block>,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Block {
    Text {
        text: String,
    },
    ToolUse {
        id: String,
        name: String,
        input: Value,
    },
    ToolResult {
        tool_use_id: String,
        content: String,
    },
    /// `thinking`, `redacted_thinking`, server-tool blocks, ...: ignored.
    #[serde(other)]
    Other,
}

#[derive(Debug, Serialize)]
struct AnthropicTool {
    name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    description: Option<String>,
    input_schema: Value,
}

#[derive(Debug, Deserialize)]
struct MessagesResponse {
    id: String,
    model: String,
    content: Vec<Block>,
    stop_reason: Option<String>,
    usage: AnthropicUsage,
}

#[derive(Debug, Default, Clone, Copy, Deserialize)]
struct AnthropicUsage {
    #[serde(default)]
    input_tokens: u64,
    #[serde(default)]
    output_tokens: u64,
    #[serde(default)]
    cache_creation_input_tokens: Option<u64>,
    #[serde(default)]
    cache_read_input_tokens: Option<u64>,
}

impl AnthropicUsage {
    /// Total prompt tokens including prompt-cache reads/writes.
    fn total_input(&self) -> u64 {
        self.input_tokens
            + self.cache_creation_input_tokens.unwrap_or(0)
            + self.cache_read_input_tokens.unwrap_or(0)
    }
}

#[derive(Debug, Deserialize)]
struct ErrorEnvelope {
    error: ErrorBody,
}

#[derive(Debug, Deserialize)]
struct ErrorBody {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    message: String,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum StreamPayload {
    MessageStart {
        message: StreamMessageStart,
    },
    ContentBlockStart {
        index: u32,
        content_block: Block,
    },
    ContentBlockDelta {
        index: u32,
        delta: BlockDelta,
    },
    ContentBlockStop {},
    MessageDelta {
        delta: MessageDeltaBody,
        #[serde(default)]
        usage: Option<AnthropicUsage>,
    },
    MessageStop {},
    Ping {},
    Error {
        error: ErrorBody,
    },
}

#[derive(Debug, Deserialize)]
struct StreamMessageStart {
    #[serde(default)]
    usage: AnthropicUsage,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum BlockDelta {
    TextDelta {
        text: String,
    },
    InputJsonDelta {
        partial_json: String,
    },
    #[serde(other)]
    Other,
}

#[derive(Debug, Deserialize)]
struct MessageDeltaBody {
    stop_reason: Option<String>,
}

// ---- translation --------------------------------------------------------------

pub(crate) fn to_messages_request(
    model: &str,
    req: &ChatRequest,
    default_max_tokens: u32,
    stream: bool,
    send_sampling_params: bool,
) -> MessagesRequest {
    let mut messages: Vec<AnthropicMessage> = Vec::new();
    for m in &req.messages {
        let (role, blocks) = match m.role {
            Role::System => continue,
            Role::User => (
                "user",
                vec![Block::Text {
                    text: m.text().to_owned(),
                }],
            ),
            Role::Tool => (
                "user",
                vec![Block::ToolResult {
                    tool_use_id: m.tool_call_id.clone().unwrap_or_default(),
                    content: m.text().to_owned(),
                }],
            ),
            Role::Assistant => {
                let mut blocks = Vec::new();
                if !m.text().is_empty() {
                    blocks.push(Block::Text {
                        text: m.text().to_owned(),
                    });
                }
                for call in &m.tool_calls {
                    blocks.push(Block::ToolUse {
                        id: call.id.clone(),
                        name: call.name.clone(),
                        input: serde_json::from_str(&call.arguments).unwrap_or_else(|_| json!({})),
                    });
                }
                ("assistant", blocks)
            }
        };
        // The Messages API wants alternating roles: merge consecutive turns
        // (e.g. several tool results answering a parallel tool call).
        match messages.last_mut() {
            Some(last) if last.role == role => last.content.extend(blocks),
            _ => messages.push(AnthropicMessage {
                role,
                content: blocks,
            }),
        }
    }

    let tool_choice = match (&req.tool_choice, req.tools.is_empty()) {
        (_, true) | (None, _) => None,
        (Some(ToolChoice::Auto), _) => Some(json!({"type": "auto"})),
        (Some(ToolChoice::None), _) => Some(json!({"type": "none"})),
        (Some(ToolChoice::Required), _) => Some(json!({"type": "any"})),
        (Some(ToolChoice::Tool(name)), _) => Some(json!({"type": "tool", "name": name})),
    };

    MessagesRequest {
        model: model.to_owned(),
        max_tokens: req.max_tokens.unwrap_or(default_max_tokens),
        system: req.system_prompt(),
        messages,
        tools: req
            .tools
            .iter()
            .map(|t| AnthropicTool {
                name: t.name.clone(),
                description: t.description.clone(),
                input_schema: t.parameters.clone(),
            })
            .collect(),
        tool_choice,
        temperature: req.temperature.filter(|_| send_sampling_params),
        top_p: req.top_p.filter(|_| send_sampling_params),
        stop_sequences: req.stop.clone(),
        stream,
    }
}

fn parse_stop_reason(raw: Option<&str>) -> FinishReason {
    match raw {
        Some("max_tokens") => FinishReason::Length,
        Some("tool_use") => FinishReason::ToolCalls,
        Some("refusal") => FinishReason::ContentFilter,
        _ => FinishReason::Stop,
    }
}

fn from_messages_response(resp: MessagesResponse) -> ChatResponse {
    let mut text = String::new();
    let mut tool_calls = Vec::new();
    for block in resp.content {
        match block {
            Block::Text { text: t } => text.push_str(&t),
            Block::ToolUse { id, name, input } => tool_calls.push(ToolCall {
                id,
                name,
                arguments: input.to_string(),
            }),
            Block::ToolResult { .. } | Block::Other => {}
        }
    }
    ChatResponse {
        id: resp.id,
        model: resp.model,
        content: (!text.is_empty()).then_some(text),
        tool_calls,
        finish_reason: parse_stop_reason(resp.stop_reason.as_deref()),
        usage: Usage::new(resp.usage.total_input(), resp.usage.output_tokens),
    }
}

fn stream_error_kind(kind: &str) -> ProviderErrorKind {
    match kind {
        "overloaded_error" => ProviderErrorKind::Overloaded,
        "rate_limit_error" => ProviderErrorKind::RateLimited,
        "not_found_error" => ProviderErrorKind::ModelNotFound,
        "invalid_request_error" => ProviderErrorKind::InvalidRequest,
        "authentication_error" | "permission_error" => ProviderErrorKind::Authentication,
        _ => ProviderErrorKind::ServerError,
    }
}

/// Translates Anthropic stream events into canonical events.
#[derive(Default)]
struct StreamTranslator {
    /// Anthropic content-block index -> OpenAI-style tool-call index.
    tool_index: HashMap<u32, u32>,
    input_tokens: u64,
    output_tokens: u64,
    stop_reason: Option<String>,
}

impl StreamTranslator {
    fn translate(
        &mut self,
        provider: &str,
        payload: StreamPayload,
    ) -> Result<Vec<StreamEvent>, ProviderError> {
        Ok(match payload {
            StreamPayload::MessageStart { message } => {
                self.input_tokens = message.usage.total_input();
                self.output_tokens = message.usage.output_tokens;
                vec![]
            }
            StreamPayload::ContentBlockStart {
                index,
                content_block,
            } => match content_block {
                Block::ToolUse { id, name, .. } => {
                    let tool_idx = self.tool_index.len() as u32;
                    self.tool_index.insert(index, tool_idx);
                    vec![StreamEvent::ToolCallStart {
                        index: tool_idx,
                        id,
                        name,
                    }]
                }
                Block::Text { text } if !text.is_empty() => vec![StreamEvent::TextDelta(text)],
                _ => vec![],
            },
            StreamPayload::ContentBlockDelta { index, delta } => match delta {
                BlockDelta::TextDelta { text } => vec![StreamEvent::TextDelta(text)],
                BlockDelta::InputJsonDelta { partial_json } => match self.tool_index.get(&index) {
                    Some(&tool_idx) if !partial_json.is_empty() => {
                        vec![StreamEvent::ToolCallDelta {
                            index: tool_idx,
                            arguments: partial_json,
                        }]
                    }
                    _ => vec![],
                },
                BlockDelta::Other => vec![],
            },
            StreamPayload::MessageDelta { delta, usage } => {
                if let Some(u) = usage {
                    self.output_tokens = u.output_tokens;
                }
                self.stop_reason = delta.stop_reason;
                vec![]
            }
            StreamPayload::MessageStop {} => vec![
                StreamEvent::Finish(parse_stop_reason(self.stop_reason.as_deref())),
                StreamEvent::Usage(Usage::new(self.input_tokens, self.output_tokens)),
            ],
            StreamPayload::ContentBlockStop {} | StreamPayload::Ping {} => vec![],
            StreamPayload::Error { error } => {
                return Err(ProviderError::new(
                    stream_error_kind(&error.kind),
                    provider,
                    error.message,
                )
                .with_code(error.kind));
            }
        })
    }
}

#[async_trait]
impl Provider for AnthropicProvider {
    fn name(&self) -> &str {
        &self.name
    }

    fn system(&self) -> &'static str {
        "anthropic"
    }

    async fn chat(&self, model: &str, req: &ChatRequest) -> Result<ChatResponse, ProviderError> {
        let resp = self.send(model, req, false).await?;
        let wire: MessagesResponse = resp.json().await.map_err(|e| {
            ProviderError::protocol(&self.name, format!("invalid response body: {e}"))
        })?;
        Ok(from_messages_response(wire))
    }

    async fn chat_stream(
        &self,
        model: &str,
        req: &ChatRequest,
    ) -> Result<ChatStream, ProviderError> {
        let resp = self.send(model, req, true).await?;
        let name = self.name.clone();
        let events = decode_stream(name.clone(), resp.bytes_stream());
        let stream = async_stream::stream! {
            let mut events = std::pin::pin!(events);
            let mut translator = StreamTranslator::default();
            while let Some(ev) = events.next().await {
                let ev = match ev {
                    Ok(ev) => ev,
                    Err(e) => { yield Err(e); return; }
                };
                if ev.data.trim().is_empty() {
                    continue;
                }
                let payload = match serde_json::from_str::<StreamPayload>(&ev.data) {
                    Ok(p) => p,
                    // Unknown event types are skipped for forward compatibility.
                    Err(_) if ev.event.as_deref().is_some_and(|e| !KNOWN_EVENTS.contains(&e)) => continue,
                    Err(e) => {
                        yield Err(ProviderError::protocol(&name, format!("invalid stream event: {e}")));
                        return;
                    }
                };
                let done = matches!(payload, StreamPayload::MessageStop {});
                match translator.translate(&name, payload) {
                    Ok(out) => for e in out { yield Ok(e); },
                    Err(e) => { yield Err(e); return; }
                }
                if done {
                    return;
                }
            }
        };
        Ok(Box::pin(stream))
    }
}

const KNOWN_EVENTS: &[&str] = &[
    "message_start",
    "content_block_start",
    "content_block_delta",
    "content_block_stop",
    "message_delta",
    "message_stop",
    "ping",
    "error",
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::canonical::{Message, ToolDefinition};

    fn tool_conversation() -> ChatRequest {
        let mut req = ChatRequest::new(
            "smart",
            vec![
                Message::system("You are terse."),
                Message::user("Weather in Paris and Rome?"),
                Message {
                    role: Role::Assistant,
                    content: Some("Checking.".into()),
                    tool_calls: vec![
                        ToolCall {
                            id: "t1".into(),
                            name: "weather".into(),
                            arguments: r#"{"city":"Paris"}"#.into(),
                        },
                        ToolCall {
                            id: "t2".into(),
                            name: "weather".into(),
                            arguments: r#"{"city":"Rome"}"#.into(),
                        },
                    ],
                    tool_call_id: None,
                },
                Message::tool_result("t1", "18C"),
                Message::tool_result("t2", "24C"),
            ],
        );
        req.tools = vec![ToolDefinition {
            name: "weather".into(),
            description: Some("Get weather".into()),
            parameters: json!({"type": "object", "properties": {"city": {"type": "string"}}}),
        }];
        req.tool_choice = Some(ToolChoice::Required);
        req.temperature = Some(0.2);
        req
    }

    #[test]
    fn request_translation_merges_tool_results_and_extracts_system() {
        let body = serde_json::to_value(to_messages_request(
            "claude-x",
            &tool_conversation(),
            1024,
            false,
            true,
        ))
        .unwrap();
        assert_eq!(body["system"], "You are terse.");
        assert_eq!(body["max_tokens"], 1024);
        assert_eq!(body["tool_choice"], json!({"type": "any"}));
        assert_eq!(body["temperature"], json!(0.2f32));
        let msgs = body["messages"].as_array().unwrap();
        assert_eq!(msgs.len(), 3, "user, assistant, merged tool results");
        assert_eq!(msgs[1]["content"][1]["type"], "tool_use");
        assert_eq!(msgs[1]["content"][1]["input"]["city"], "Paris");
        assert_eq!(msgs[2]["role"], "user");
        assert_eq!(msgs[2]["content"].as_array().unwrap().len(), 2);
        assert_eq!(msgs[2]["content"][0]["type"], "tool_result");
        assert!(body.get("stream").is_none());
    }

    #[test]
    fn new_api_version_drops_sampling_params() {
        let body = serde_json::to_value(to_messages_request(
            "m",
            &tool_conversation(),
            1024,
            true,
            false,
        ))
        .unwrap();
        assert!(body.get("temperature").is_none());
        assert_eq!(body["stream"], true);
    }

    #[test]
    fn response_translation_ignores_thinking_blocks() {
        let wire: MessagesResponse = serde_json::from_value(json!({
            "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-x",
            "content": [
                {"type": "thinking", "thinking": "", "signature": "abc"},
                {"type": "text", "text": "Let me look."},
                {"type": "tool_use", "id": "toolu_1", "name": "weather", "input": {"city": "Paris"}}
            ],
            "stop_reason": "tool_use",
            "usage": {"input_tokens": 10, "output_tokens": 7, "cache_read_input_tokens": 5}
        }))
        .unwrap();
        let resp = from_messages_response(wire);
        assert_eq!(resp.content.as_deref(), Some("Let me look."));
        assert_eq!(resp.tool_calls[0].arguments, r#"{"city":"Paris"}"#);
        assert_eq!(resp.finish_reason, FinishReason::ToolCalls);
        assert_eq!(resp.usage, Usage::new(15, 7));
    }

    #[test]
    fn stream_translation_maps_block_indexes_to_tool_indexes() {
        let mut t = StreamTranslator::default();
        let payloads = [
            json!({"type":"message_start","message":{"id":"m","usage":{"input_tokens":12,"output_tokens":1}}}),
            json!({"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}),
            json!({"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"hmm"}}),
            json!({"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}}),
            json!({"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"Hi"}}),
            json!({"type":"content_block_start","index":2,"content_block":{"type":"tool_use","id":"toolu_1","name":"f","input":{}}}),
            json!({"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"{\"a\":1}"}}),
            json!({"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":9}}),
            json!({"type":"message_stop"}),
        ];
        let events: Vec<StreamEvent> = payloads
            .into_iter()
            .flat_map(|p| {
                t.translate("a", serde_json::from_value(p).unwrap())
                    .unwrap()
            })
            .collect();
        assert_eq!(
            events,
            vec![
                StreamEvent::TextDelta("Hi".into()),
                StreamEvent::ToolCallStart {
                    index: 0,
                    id: "toolu_1".into(),
                    name: "f".into()
                },
                StreamEvent::ToolCallDelta {
                    index: 0,
                    arguments: "{\"a\":1}".into()
                },
                StreamEvent::Finish(FinishReason::ToolCalls),
                StreamEvent::Usage(Usage::new(12, 9)),
            ]
        );
    }

    #[test]
    fn stream_error_event_is_classified() {
        let mut t = StreamTranslator::default();
        let err = t
            .translate(
                "a",
                serde_json::from_value(json!({"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}})).unwrap(),
            )
            .unwrap_err();
        assert_eq!(err.kind, ProviderErrorKind::Overloaded);
        assert_eq!(err.upstream_code.as_deref(), Some("overloaded_error"));
    }
}
