//! OpenAI Chat Completions wire format.
//!
//! Used in both directions: inbound (the gateway's public API) and outbound
//! (the OpenAI-compatible provider for OpenAI, vLLM, Ollama, ...).

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::canonical::{
    ChatRequest, ChatResponse, FinishReason, Message, Role, StreamEvent, ToolCall, ToolChoice,
    ToolDefinition, Usage,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<Tool>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<ToolChoiceWire>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_completion_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop: Option<StopWire>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream_options: Option<StreamOptions>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub user: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: Option<MessageContent>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<WireToolCall>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum MessageContent {
    Text(String),
    Parts(Vec<ContentPart>),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContentPart {
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WireToolCall {
    pub id: String,
    #[serde(rename = "type", default = "function_type")]
    pub kind: String,
    pub function: FunctionCall,
}

fn function_type() -> String {
    "function".into()
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FunctionCall {
    pub name: String,
    #[serde(default)]
    pub arguments: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Tool {
    #[serde(rename = "type", default = "function_type")]
    pub kind: String,
    pub function: FunctionDef,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FunctionDef {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parameters: Option<Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ToolChoiceWire {
    Mode(String),
    Named {
        #[serde(rename = "type")]
        kind: String,
        function: NamedFunction,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NamedFunction {
    pub name: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum StopWire {
    One(String),
    Many(Vec<String>),
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct StreamOptions {
    #[serde(default)]
    pub include_usage: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionResponse {
    pub id: String,
    #[serde(default = "completion_object")]
    pub object: String,
    #[serde(default)]
    pub created: i64,
    pub model: String,
    pub choices: Vec<Choice>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<WireUsage>,
}

fn completion_object() -> String {
    "chat.completion".into()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Choice {
    #[serde(default)]
    pub index: u32,
    pub message: ResponseMessage,
    #[serde(default)]
    pub finish_reason: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResponseMessage {
    pub role: String,
    #[serde(default)]
    pub content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<WireToolCall>>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WireUsage {
    #[serde(default)]
    pub prompt_tokens: u64,
    #[serde(default)]
    pub completion_tokens: u64,
    #[serde(default)]
    pub total_tokens: u64,
}

impl From<Usage> for WireUsage {
    fn from(u: Usage) -> Self {
        Self {
            prompt_tokens: u.input_tokens,
            completion_tokens: u.output_tokens,
            total_tokens: u.total(),
        }
    }
}

impl From<WireUsage> for Usage {
    fn from(u: WireUsage) -> Self {
        Usage::new(u.prompt_tokens, u.completion_tokens)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionChunk {
    pub id: String,
    #[serde(default = "chunk_object")]
    pub object: String,
    #[serde(default)]
    pub created: i64,
    #[serde(default)]
    pub model: String,
    #[serde(default)]
    pub choices: Vec<ChunkChoice>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<WireUsage>,
}

fn chunk_object() -> String {
    "chat.completion.chunk".into()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChunkChoice {
    #[serde(default)]
    pub index: u32,
    #[serde(default)]
    pub delta: Delta,
    /// Always serialized (as `null` mid-stream), like OpenAI does.
    #[serde(default)]
    pub finish_reason: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Delta {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCallDelta>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCallDelta {
    pub index: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(rename = "type", default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub function: Option<FunctionDelta>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FunctionDelta {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arguments: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelList {
    pub object: String,
    pub data: Vec<ModelObject>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelObject {
    pub id: String,
    pub object: String,
    pub created: i64,
    pub owned_by: String,
}

/// OpenAI error envelope, used to parse upstream errors.
#[derive(Debug, Deserialize)]
pub struct ErrorEnvelope {
    pub error: ErrorBody,
}

#[derive(Debug, Deserialize)]
pub struct ErrorBody {
    #[serde(default)]
    pub message: String,
    #[serde(rename = "type", default)]
    pub kind: Option<String>,
    #[serde(default)]
    pub code: Option<Value>,
}

impl ErrorBody {
    /// `code` may be a string or a number depending on the server.
    pub fn code_string(&self) -> Option<String> {
        match &self.code {
            Some(Value::String(s)) => Some(s.clone()),
            Some(Value::Number(n)) => Some(n.to_string()),
            _ => self.kind.clone(),
        }
    }
}

pub fn parse_finish_reason(raw: Option<&str>) -> FinishReason {
    match raw {
        Some("length") => FinishReason::Length,
        Some("tool_calls" | "function_call") => FinishReason::ToolCalls,
        Some("content_filter") => FinishReason::ContentFilter,
        _ => FinishReason::Stop,
    }
}

fn parse_role(raw: &str) -> Result<Role, String> {
    match raw {
        "system" | "developer" => Ok(Role::System),
        "user" => Ok(Role::User),
        "assistant" => Ok(Role::Assistant),
        "tool" => Ok(Role::Tool),
        other => Err(format!("unsupported message role '{other}'")),
    }
}

fn role_str(role: Role) -> &'static str {
    match role {
        Role::System => "system",
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::Tool => "tool",
    }
}

impl ChatCompletionRequest {
    /// Inbound translation: validate and convert to the canonical request.
    pub fn into_canonical(self) -> Result<ChatRequest, String> {
        if self.model.trim().is_empty() {
            return Err("'model' is required".into());
        }
        if self.messages.is_empty() {
            return Err("'messages' must contain at least one message".into());
        }
        let messages = self
            .messages
            .into_iter()
            .map(|m| {
                let role = parse_role(&m.role)?;
                let content = match m.content {
                    None => None,
                    Some(MessageContent::Text(t)) => Some(t),
                    Some(MessageContent::Parts(parts)) => {
                        let mut text = String::new();
                        for part in parts {
                            match (part.kind.as_str(), part.text) {
                                ("text", Some(t)) => text.push_str(&t),
                                (kind, _) => {
                                    return Err(format!(
                                        "content part type '{kind}' is not supported (text only)"
                                    ));
                                }
                            }
                        }
                        Some(text)
                    }
                };
                if role == Role::Tool && m.tool_call_id.is_none() {
                    return Err("tool messages require 'tool_call_id'".into());
                }
                Ok(Message {
                    role,
                    content,
                    tool_calls: m
                        .tool_calls
                        .unwrap_or_default()
                        .into_iter()
                        .map(|c| ToolCall {
                            id: c.id,
                            name: c.function.name,
                            arguments: c.function.arguments,
                        })
                        .collect(),
                    tool_call_id: m.tool_call_id,
                })
            })
            .collect::<Result<Vec<_>, String>>()?;

        let tools = self
            .tools
            .unwrap_or_default()
            .into_iter()
            .map(|t| ToolDefinition {
                name: t.function.name,
                description: t.function.description,
                parameters: t
                    .function
                    .parameters
                    .unwrap_or_else(|| serde_json::json!({"type": "object", "properties": {}})),
            })
            .collect();

        let tool_choice = match self.tool_choice {
            None => None,
            Some(ToolChoiceWire::Mode(m)) => Some(match m.as_str() {
                "auto" => ToolChoice::Auto,
                "none" => ToolChoice::None,
                "required" => ToolChoice::Required,
                other => return Err(format!("unsupported tool_choice '{other}'")),
            }),
            Some(ToolChoiceWire::Named { function, .. }) => Some(ToolChoice::Tool(function.name)),
        };

        Ok(ChatRequest {
            model: self.model,
            messages,
            tools,
            tool_choice,
            max_tokens: self.max_completion_tokens.or(self.max_tokens),
            temperature: self.temperature,
            top_p: self.top_p,
            stop: match self.stop {
                None => Vec::new(),
                Some(StopWire::One(s)) => vec![s],
                Some(StopWire::Many(v)) => v,
            },
            stream: self.stream.unwrap_or(false),
            include_usage: self.stream_options.is_some_and(|o| o.include_usage),
            user: self.user,
        })
    }

    /// Outbound translation for OpenAI-compatible providers.
    pub fn from_canonical(model: &str, req: &ChatRequest, stream: bool) -> Self {
        Self {
            model: model.to_owned(),
            messages: req
                .messages
                .iter()
                .map(|m| ChatMessage {
                    role: role_str(m.role).into(),
                    content: m.content.clone().map(MessageContent::Text),
                    name: None,
                    tool_calls: (!m.tool_calls.is_empty()).then(|| {
                        m.tool_calls
                            .iter()
                            .map(|c| WireToolCall {
                                id: c.id.clone(),
                                kind: function_type(),
                                function: FunctionCall {
                                    name: c.name.clone(),
                                    arguments: c.arguments.clone(),
                                },
                            })
                            .collect()
                    }),
                    tool_call_id: m.tool_call_id.clone(),
                })
                .collect(),
            tools: (!req.tools.is_empty()).then(|| {
                req.tools
                    .iter()
                    .map(|t| Tool {
                        kind: function_type(),
                        function: FunctionDef {
                            name: t.name.clone(),
                            description: t.description.clone(),
                            parameters: Some(t.parameters.clone()),
                        },
                    })
                    .collect()
            }),
            tool_choice: req.tool_choice.as_ref().map(|c| match c {
                ToolChoice::Auto => ToolChoiceWire::Mode("auto".into()),
                ToolChoice::None => ToolChoiceWire::Mode("none".into()),
                ToolChoice::Required => ToolChoiceWire::Mode("required".into()),
                ToolChoice::Tool(name) => ToolChoiceWire::Named {
                    kind: function_type(),
                    function: NamedFunction { name: name.clone() },
                },
            }),
            max_tokens: req.max_tokens,
            max_completion_tokens: None,
            temperature: req.temperature,
            top_p: req.top_p,
            stop: (!req.stop.is_empty()).then(|| StopWire::Many(req.stop.clone())),
            stream: stream.then_some(true),
            // Always ask for usage so the gateway can account tokens on streams.
            stream_options: stream.then_some(StreamOptions {
                include_usage: true,
            }),
            user: req.user.clone(),
        }
    }
}

impl ChatCompletionResponse {
    pub fn from_canonical(resp: &ChatResponse, created: i64) -> Self {
        Self {
            id: resp.id.clone(),
            object: completion_object(),
            created,
            model: resp.model.clone(),
            choices: vec![Choice {
                index: 0,
                message: ResponseMessage {
                    role: "assistant".into(),
                    content: resp.content.clone(),
                    tool_calls: (!resp.tool_calls.is_empty()).then(|| {
                        resp.tool_calls
                            .iter()
                            .map(|c| WireToolCall {
                                id: c.id.clone(),
                                kind: function_type(),
                                function: FunctionCall {
                                    name: c.name.clone(),
                                    arguments: c.arguments.clone(),
                                },
                            })
                            .collect()
                    }),
                },
                finish_reason: Some(resp.finish_reason.as_openai().into()),
            }],
            usage: Some(resp.usage.into()),
        }
    }

    pub fn into_canonical(self) -> Result<ChatResponse, String> {
        let choice = self
            .choices
            .into_iter()
            .next()
            .ok_or("response contained no choices")?;
        Ok(ChatResponse {
            id: self.id,
            model: self.model,
            content: choice.message.content,
            tool_calls: choice
                .message
                .tool_calls
                .unwrap_or_default()
                .into_iter()
                .map(|c| ToolCall {
                    id: c.id,
                    name: c.function.name,
                    arguments: c.function.arguments,
                })
                .collect(),
            finish_reason: parse_finish_reason(choice.finish_reason.as_deref()),
            usage: self.usage.map(Usage::from).unwrap_or_default(),
        })
    }
}

impl ChatCompletionChunk {
    /// Decode an upstream chunk into canonical events.
    pub fn into_events(self) -> Vec<StreamEvent> {
        let mut events = Vec::new();
        for choice in self.choices.into_iter().filter(|c| c.index == 0) {
            if let Some(text) = choice.delta.content.filter(|t| !t.is_empty()) {
                events.push(StreamEvent::TextDelta(text));
            }
            for call in choice.delta.tool_calls.unwrap_or_default() {
                let function = call.function.unwrap_or_default();
                if let (Some(id), Some(name)) = (call.id, function.name) {
                    events.push(StreamEvent::ToolCallStart {
                        index: call.index,
                        id,
                        name,
                    });
                }
                if let Some(arguments) = function.arguments.filter(|a| !a.is_empty()) {
                    events.push(StreamEvent::ToolCallDelta {
                        index: call.index,
                        arguments,
                    });
                }
            }
            if let Some(reason) = choice.finish_reason {
                events.push(StreamEvent::Finish(parse_finish_reason(Some(&reason))));
            }
        }
        if let Some(usage) = self.usage {
            events.push(StreamEvent::Usage(usage.into()));
        }
        events
    }
}

/// Encodes canonical stream events into outbound OpenAI chunks.
#[derive(Debug)]
pub struct ChunkEncoder {
    id: String,
    model: String,
    created: i64,
    sent_role: bool,
}

impl ChunkEncoder {
    pub fn new(id: String, model: String, created: i64) -> Self {
        Self {
            id,
            model,
            created,
            sent_role: false,
        }
    }

    fn chunk(&self, delta: Delta, finish_reason: Option<String>) -> ChatCompletionChunk {
        ChatCompletionChunk {
            id: self.id.clone(),
            object: chunk_object(),
            created: self.created,
            model: self.model.clone(),
            choices: vec![ChunkChoice {
                index: 0,
                delta,
                finish_reason,
            }],
            usage: None,
        }
    }

    fn role(&mut self) -> Option<String> {
        (!std::mem::replace(&mut self.sent_role, true)).then(|| "assistant".into())
    }

    /// Returns `None` for events that do not map to a chunk (usage is emitted separately).
    pub fn encode(&mut self, event: &StreamEvent) -> Option<ChatCompletionChunk> {
        let delta = match event {
            StreamEvent::TextDelta(text) => Delta {
                role: self.role(),
                content: Some(text.clone()),
                tool_calls: None,
            },
            StreamEvent::ToolCallStart { index, id, name } => Delta {
                role: self.role(),
                content: None,
                tool_calls: Some(vec![ToolCallDelta {
                    index: *index,
                    id: Some(id.clone()),
                    kind: Some(function_type()),
                    function: Some(FunctionDelta {
                        name: Some(name.clone()),
                        arguments: Some(String::new()),
                    }),
                }]),
            },
            StreamEvent::ToolCallDelta { index, arguments } => Delta {
                role: None,
                content: None,
                tool_calls: Some(vec![ToolCallDelta {
                    index: *index,
                    id: None,
                    kind: None,
                    function: Some(FunctionDelta {
                        name: None,
                        arguments: Some(arguments.clone()),
                    }),
                }]),
            },
            StreamEvent::Finish(reason) => {
                return Some(self.chunk(Delta::default(), Some(reason.as_openai().into())));
            }
            StreamEvent::Usage(_) => return None,
        };
        Some(self.chunk(delta, None))
    }

    /// Final usage-only chunk (`choices: []`), sent when `stream_options.include_usage`.
    pub fn usage_chunk(&self, usage: Usage) -> ChatCompletionChunk {
        ChatCompletionChunk {
            id: self.id.clone(),
            object: chunk_object(),
            created: self.created,
            model: self.model.clone(),
            choices: Vec::new(),
            usage: Some(usage.into()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn inbound_request_with_tools_and_parts() {
        let raw = json!({
            "model": "smart",
            "messages": [
                {"role": "system", "content": "be brief"},
                {"role": "user", "content": [{"type": "text", "text": "weather in "}, {"type": "text", "text": "Paris?"}]},
                {"role": "assistant", "content": null, "tool_calls": [
                    {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}}
                ]},
                {"role": "tool", "tool_call_id": "call_1", "content": "18C"}
            ],
            "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}],
            "tool_choice": {"type": "function", "function": {"name": "get_weather"}},
            "stop": "END",
            "max_completion_tokens": 64,
            "stream": true,
            "stream_options": {"include_usage": true}
        });
        let req: ChatCompletionRequest = serde_json::from_value(raw).unwrap();
        let canon = req.into_canonical().unwrap();
        assert_eq!(canon.messages[1].text(), "weather in Paris?");
        assert_eq!(canon.messages[2].tool_calls[0].name, "get_weather");
        assert_eq!(canon.messages[3].tool_call_id.as_deref(), Some("call_1"));
        assert_eq!(
            canon.tool_choice,
            Some(ToolChoice::Tool("get_weather".into()))
        );
        assert_eq!(canon.stop, vec!["END"]);
        assert_eq!(canon.max_tokens, Some(64));
        assert!(canon.stream && canon.include_usage);
    }

    #[test]
    fn rejects_image_parts_and_missing_tool_call_id() {
        let req: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "m",
            "messages": [{"role": "user", "content": [{"type": "image_url"}]}]
        }))
        .unwrap();
        assert!(req.into_canonical().unwrap_err().contains("image_url"));
        let req: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "m", "messages": [{"role": "tool", "content": "x"}]
        }))
        .unwrap();
        assert!(req.into_canonical().is_err());
    }

    #[test]
    fn outbound_round_trip_preserves_tool_calls() {
        let mut req = ChatRequest::new("smart", vec![Message::user("hi")]);
        req.messages.push(Message {
            role: Role::Assistant,
            content: None,
            tool_calls: vec![ToolCall {
                id: "c1".into(),
                name: "f".into(),
                arguments: "{}".into(),
            }],
            tool_call_id: None,
        });
        let wire = ChatCompletionRequest::from_canonical("gpt-x", &req, true);
        let v = serde_json::to_value(&wire).unwrap();
        assert_eq!(v["model"], "gpt-x");
        assert_eq!(v["stream_options"]["include_usage"], true);
        assert_eq!(v["messages"][1]["tool_calls"][0]["function"]["name"], "f");
        let back: ChatCompletionRequest = serde_json::from_value(v).unwrap();
        assert_eq!(
            back.into_canonical().unwrap().messages[1].tool_calls.len(),
            1
        );
    }

    #[test]
    fn chunk_decoding_handles_tool_calls_and_usage() {
        let chunks = [
            json!({"id":"x","choices":[{"index":0,"delta":{"role":"assistant","tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"f","arguments":""}}]},"finish_reason":null}]}),
            json!({"id":"x","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"a\":1}"}}]},"finish_reason":null}]}),
            json!({"id":"x","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}),
            json!({"id":"x","choices":[],"usage":{"prompt_tokens":3,"completion_tokens":4,"total_tokens":7}}),
        ];
        let events: Vec<StreamEvent> = chunks
            .into_iter()
            .flat_map(|c| {
                serde_json::from_value::<ChatCompletionChunk>(c)
                    .unwrap()
                    .into_events()
            })
            .collect();
        assert_eq!(
            events,
            vec![
                StreamEvent::ToolCallStart {
                    index: 0,
                    id: "call_1".into(),
                    name: "f".into()
                },
                StreamEvent::ToolCallDelta {
                    index: 0,
                    arguments: "{\"a\":1}".into()
                },
                StreamEvent::Finish(FinishReason::ToolCalls),
                StreamEvent::Usage(Usage::new(3, 4)),
            ]
        );
    }

    #[test]
    fn encoder_sends_role_once_and_null_finish_reason() {
        let mut enc = ChunkEncoder::new("id".into(), "m".into(), 1);
        let first = serde_json::to_value(enc.encode(&StreamEvent::TextDelta("a".into()))).unwrap();
        let second = serde_json::to_value(enc.encode(&StreamEvent::TextDelta("b".into()))).unwrap();
        assert_eq!(first["choices"][0]["delta"]["role"], "assistant");
        assert!(second["choices"][0]["delta"].get("role").is_none());
        assert!(second["choices"][0]["finish_reason"].is_null());
        assert!(enc.encode(&StreamEvent::Usage(Usage::default())).is_none());
    }
}
