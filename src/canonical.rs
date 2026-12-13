//! Canonical, provider-neutral request/response model.
//!
//! Every inbound API (today: OpenAI Chat Completions) is translated *into* these
//! types, and every provider translates *from* them. Adding a provider therefore
//! means writing one translation pair, not N×M adapters.

use std::pin::Pin;

use futures::Stream;
use serde::{Deserialize, Serialize};

use crate::error::ProviderError;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

/// A single conversation turn. Text-only today; multimodal parts are on the roadmap.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Message {
    pub role: Role,
    pub content: Option<String>,
    /// Tool calls made by the assistant in this turn.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCall>,
    /// For `Role::Tool`: which tool call this message answers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

impl Message {
    pub fn new(role: Role, content: impl Into<String>) -> Self {
        Self {
            role,
            content: Some(content.into()),
            tool_calls: Vec::new(),
            tool_call_id: None,
        }
    }

    pub fn system(content: impl Into<String>) -> Self {
        Self::new(Role::System, content)
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self::new(Role::User, content)
    }

    pub fn assistant(content: impl Into<String>) -> Self {
        Self::new(Role::Assistant, content)
    }

    pub fn tool_result(tool_call_id: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: Role::Tool,
            content: Some(content.into()),
            tool_calls: Vec::new(),
            tool_call_id: Some(tool_call_id.into()),
        }
    }

    /// Text content or the empty string.
    pub fn text(&self) -> &str {
        self.content.as_deref().unwrap_or_default()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    /// JSON-encoded arguments, exactly as produced by the model.
    pub arguments: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolDefinition {
    pub name: String,
    pub description: Option<String>,
    /// JSON Schema for the tool input.
    pub parameters: serde_json::Value,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolChoice {
    Auto,
    None,
    Required,
    Tool(String),
}

/// Provider-neutral chat request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChatRequest {
    /// The model alias (or model id) the client asked for.
    pub model: String,
    pub messages: Vec<Message>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tools: Vec<ToolDefinition>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<ToolChoice>,
    pub max_tokens: Option<u32>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stop: Vec<String>,
    pub stream: bool,
    /// Client asked for a final usage chunk in the SSE stream.
    pub include_usage: bool,
    pub user: Option<String>,
}

impl ChatRequest {
    /// Minimal constructor, mostly for tests and benchmarks.
    pub fn new(model: impl Into<String>, messages: Vec<Message>) -> Self {
        Self {
            model: model.into(),
            messages,
            tools: Vec::new(),
            tool_choice: None,
            max_tokens: None,
            temperature: None,
            top_p: None,
            stop: Vec::new(),
            stream: false,
            include_usage: false,
            user: None,
        }
    }

    /// All system messages joined; most providers take the system prompt out-of-band.
    pub fn system_prompt(&self) -> Option<String> {
        let parts: Vec<&str> = self
            .messages
            .iter()
            .filter(|m| m.role == Role::System)
            .map(Message::text)
            .filter(|t| !t.is_empty())
            .collect();
        (!parts.is_empty()).then(|| parts.join("\n\n"))
    }

    /// Cheap pre-flight token estimate (~4 chars/token) used for rate limiting
    /// before the provider tells us the real number.
    pub fn estimate_input_tokens(&self) -> u64 {
        let chars: usize = self
            .messages
            .iter()
            .map(|m| {
                m.text().len()
                    + m.tool_calls
                        .iter()
                        .map(|c| c.name.len() + c.arguments.len())
                        .sum::<usize>()
            })
            .sum::<usize>()
            + self
                .tools
                .iter()
                .map(|t| t.name.len() + t.parameters.to_string().len())
                .sum::<usize>();
        (chars as u64).div_ceil(4).max(1)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FinishReason {
    Stop,
    Length,
    ToolCalls,
    ContentFilter,
}

impl FinishReason {
    pub fn as_openai(self) -> &'static str {
        match self {
            Self::Stop => "stop",
            Self::Length => "length",
            Self::ToolCalls => "tool_calls",
            Self::ContentFilter => "content_filter",
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Usage {
    pub input_tokens: u64,
    pub output_tokens: u64,
}

impl Usage {
    pub fn new(input_tokens: u64, output_tokens: u64) -> Self {
        Self {
            input_tokens,
            output_tokens,
        }
    }

    pub fn total(&self) -> u64 {
        self.input_tokens + self.output_tokens
    }
}

/// Provider-neutral, non-streaming response.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChatResponse {
    pub id: String,
    /// The provider model id that actually served the request.
    pub model: String,
    pub content: Option<String>,
    #[serde(default)]
    pub tool_calls: Vec<ToolCall>,
    pub finish_reason: FinishReason,
    pub usage: Usage,
}

/// One event of a streamed response.
#[derive(Debug, Clone, PartialEq)]
pub enum StreamEvent {
    TextDelta(String),
    /// A new tool call begins. `index` counts tool calls only (OpenAI semantics).
    ToolCallStart {
        index: u32,
        id: String,
        name: String,
    },
    /// A fragment of the JSON arguments of tool call `index`.
    ToolCallDelta {
        index: u32,
        arguments: String,
    },
    Finish(FinishReason),
    Usage(Usage),
}

impl StreamEvent {
    /// Whether this event carries model output (used to measure time-to-first-token).
    pub fn is_content(&self) -> bool {
        matches!(
            self,
            Self::TextDelta(_) | Self::ToolCallStart { .. } | Self::ToolCallDelta { .. }
        )
    }
}

pub type ChatStream = Pin<Box<dyn Stream<Item = Result<StreamEvent, ProviderError>> + Send>>;

/// Folds stream events back into a [`ChatResponse`]; used for accounting and tests.
#[derive(Debug, Default)]
pub struct StreamAccumulator {
    text: String,
    tool_calls: Vec<ToolCall>,
    finish: Option<FinishReason>,
    usage: Option<Usage>,
}

impl StreamAccumulator {
    pub fn push(&mut self, event: &StreamEvent) {
        match event {
            StreamEvent::TextDelta(t) => self.text.push_str(t),
            StreamEvent::ToolCallStart { index, id, name } => {
                let idx = *index as usize;
                if self.tool_calls.len() <= idx {
                    self.tool_calls.resize_with(idx + 1, || ToolCall {
                        id: String::new(),
                        name: String::new(),
                        arguments: String::new(),
                    });
                }
                self.tool_calls[idx].id.clone_from(id);
                self.tool_calls[idx].name.clone_from(name);
            }
            StreamEvent::ToolCallDelta { index, arguments } => {
                if let Some(call) = self.tool_calls.get_mut(*index as usize) {
                    call.arguments.push_str(arguments);
                }
            }
            StreamEvent::Finish(reason) => self.finish = Some(*reason),
            StreamEvent::Usage(u) => self.usage = Some(*u),
        }
    }

    pub fn usage(&self) -> Option<Usage> {
        self.usage
    }

    /// Output length estimate when the provider did not report usage.
    pub fn estimate_output_tokens(&self) -> u64 {
        let chars = self.text.len()
            + self
                .tool_calls
                .iter()
                .map(|c| c.arguments.len())
                .sum::<usize>();
        (chars as u64).div_ceil(4)
    }

    pub fn into_response(self, id: String, model: String) -> ChatResponse {
        let usage = self.usage.unwrap_or_default();
        let finish_reason = self.finish.unwrap_or(if self.tool_calls.is_empty() {
            FinishReason::Stop
        } else {
            FinishReason::ToolCalls
        });
        ChatResponse {
            id,
            model,
            content: (!self.text.is_empty()).then_some(self.text),
            tool_calls: self.tool_calls,
            finish_reason,
            usage,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn system_prompt_joins_system_messages() {
        let req = ChatRequest::new(
            "m",
            vec![
                Message::system("a"),
                Message::user("hi"),
                Message::system("b"),
            ],
        );
        assert_eq!(req.system_prompt().as_deref(), Some("a\n\nb"));
        assert_eq!(
            ChatRequest::new("m", vec![Message::user("x")]).system_prompt(),
            None
        );
    }

    #[test]
    fn token_estimate_is_positive_and_scales() {
        let short = ChatRequest::new("m", vec![Message::user("hi")]);
        let long = ChatRequest::new("m", vec![Message::user("x".repeat(400))]);
        assert_eq!(short.estimate_input_tokens(), 1);
        assert_eq!(long.estimate_input_tokens(), 100);
    }

    #[test]
    fn accumulator_rebuilds_tool_calls() {
        let mut acc = StreamAccumulator::default();
        for ev in [
            StreamEvent::TextDelta("Let me check".into()),
            StreamEvent::ToolCallStart {
                index: 0,
                id: "call_1".into(),
                name: "get_weather".into(),
            },
            StreamEvent::ToolCallDelta {
                index: 0,
                arguments: "{\"city\":".into(),
            },
            StreamEvent::ToolCallDelta {
                index: 0,
                arguments: "\"Paris\"}".into(),
            },
            StreamEvent::Finish(FinishReason::ToolCalls),
            StreamEvent::Usage(Usage::new(10, 5)),
        ] {
            acc.push(&ev);
        }
        let resp = acc.into_response("id".into(), "model".into());
        assert_eq!(resp.content.as_deref(), Some("Let me check"));
        assert_eq!(resp.tool_calls[0].arguments, "{\"city\":\"Paris\"}");
        assert_eq!(resp.finish_reason, FinishReason::ToolCalls);
        assert_eq!(resp.usage.total(), 15);
    }
}
