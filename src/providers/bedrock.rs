//! Amazon Bedrock provider using the Converse / ConverseStream APIs.
//!
//! The AWS SDK's own retries are disabled: retry, backoff, timeouts and
//! fallback are owned by the gateway's router so that a throttled Bedrock
//! region fails over quickly instead of being retried inside the SDK
//! (retry amplification) while the client waits.

use std::collections::HashMap;
use std::fmt::Debug;

use async_trait::async_trait;
use aws_sdk_bedrockruntime::Client;
use aws_sdk_bedrockruntime::config::retry::RetryConfig;
use aws_sdk_bedrockruntime::config::{BehaviorVersion, Region};
use aws_sdk_bedrockruntime::error::{DisplayErrorContext, ProvideErrorMetadata, SdkError};
use aws_sdk_bedrockruntime::operation::RequestId;
use aws_sdk_bedrockruntime::types::error::ConverseStreamOutputError;
use aws_sdk_bedrockruntime::types::{
    AnyToolChoice, AutoToolChoice, ContentBlock, ContentBlockDelta, ContentBlockStart,
    ConversationRole, ConverseOutput, ConverseStreamOutput, InferenceConfiguration,
    Message as BedrockMessage, SpecificToolChoice, StopReason, SystemContentBlock, Tool,
    ToolChoice as BedrockToolChoice, ToolConfiguration, ToolInputSchema, ToolResultBlock,
    ToolResultContentBlock, ToolSpecification, ToolUseBlock,
};
use aws_smithy_types::{Document, Number};
use serde_json::Value;

use super::Provider;
use crate::canonical::{
    ChatRequest, ChatResponse, ChatStream, FinishReason, Role, StreamEvent, ToolCall, ToolChoice,
    Usage,
};
use crate::error::{ProviderError, ProviderErrorKind};

pub struct BedrockProvider {
    name: String,
    client: Client,
}

impl BedrockProvider {
    /// Wrap a pre-built client (tests point it at a mock endpoint).
    pub fn from_client(name: impl Into<String>, client: Client) -> Self {
        Self {
            name: name.into(),
            client,
        }
    }

    /// Build from the standard AWS credential/region chain.
    pub async fn from_env(
        name: &str,
        region: Option<String>,
        endpoint_url: Option<String>,
        profile: Option<String>,
    ) -> Self {
        let mut loader = aws_config::defaults(BehaviorVersion::latest());
        if let Some(region) = region {
            loader = loader.region(Region::new(region));
        }
        if let Some(profile) = profile {
            loader = loader.profile_name(profile);
        }
        let shared = loader.load().await;
        let mut builder = aws_sdk_bedrockruntime::config::Builder::from(&shared)
            .retry_config(RetryConfig::disabled());
        if let Some(url) = endpoint_url {
            builder = builder.endpoint_url(url);
        }
        Self::from_client(name, Client::from_conf(builder.build()))
    }
}

/// The pieces of a Converse request derived from a canonical request.
#[derive(Debug)]
pub struct ConverseParts {
    pub messages: Vec<BedrockMessage>,
    pub system: Option<Vec<SystemContentBlock>>,
    pub inference: InferenceConfiguration,
    pub tool_config: Option<ToolConfiguration>,
}

fn invalid(provider: &str, what: impl std::fmt::Display) -> ProviderError {
    ProviderError::new(
        ProviderErrorKind::InvalidRequest,
        provider,
        what.to_string(),
    )
}

pub fn to_converse_parts(
    provider: &str,
    req: &ChatRequest,
) -> Result<ConverseParts, ProviderError> {
    let mut grouped: Vec<(ConversationRole, Vec<ContentBlock>)> = Vec::new();
    for m in &req.messages {
        let (role, blocks) = match m.role {
            Role::System => continue,
            Role::User => (
                ConversationRole::User,
                vec![ContentBlock::Text(m.text().to_owned())],
            ),
            Role::Tool => {
                let block = ToolResultBlock::builder()
                    .tool_use_id(m.tool_call_id.clone().unwrap_or_default())
                    .content(ToolResultContentBlock::Text(m.text().to_owned()))
                    .build()
                    .map_err(|e| invalid(provider, e))?;
                (
                    ConversationRole::User,
                    vec![ContentBlock::ToolResult(block)],
                )
            }
            Role::Assistant => {
                let mut blocks = Vec::new();
                if !m.text().is_empty() {
                    blocks.push(ContentBlock::Text(m.text().to_owned()));
                }
                for call in &m.tool_calls {
                    let input: Value = serde_json::from_str(&call.arguments)
                        .unwrap_or_else(|_| Value::Object(Default::default()));
                    let block = ToolUseBlock::builder()
                        .tool_use_id(&call.id)
                        .name(&call.name)
                        .input(json_to_document(&input))
                        .build()
                        .map_err(|e| invalid(provider, e))?;
                    blocks.push(ContentBlock::ToolUse(block));
                }
                (ConversationRole::Assistant, blocks)
            }
        };
        // Converse requires alternating roles; merge consecutive same-role turns.
        match grouped.last_mut() {
            Some((last_role, last_blocks)) if *last_role == role => last_blocks.extend(blocks),
            _ => grouped.push((role, blocks)),
        }
    }
    let messages = grouped
        .into_iter()
        .map(|(role, content)| {
            BedrockMessage::builder()
                .role(role)
                .set_content(Some(content))
                .build()
                .map_err(|e| invalid(provider, e))
        })
        .collect::<Result<Vec<_>, _>>()?;

    let inference = InferenceConfiguration::builder()
        .set_max_tokens(req.max_tokens.map(|t| t.min(i32::MAX as u32) as i32))
        .set_temperature(req.temperature)
        .set_top_p(req.top_p)
        .set_stop_sequences((!req.stop.is_empty()).then(|| req.stop.clone()))
        .build();

    // Converse has no "none" tool choice: omit the tools entirely instead.
    let tool_config = if req.tools.is_empty() || req.tool_choice == Some(ToolChoice::None) {
        None
    } else {
        let tools = req
            .tools
            .iter()
            .map(|t| {
                ToolSpecification::builder()
                    .name(&t.name)
                    .set_description(t.description.clone())
                    .input_schema(ToolInputSchema::Json(json_to_document(&t.parameters)))
                    .build()
                    .map(Tool::ToolSpec)
                    .map_err(|e| invalid(provider, e))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let choice = match &req.tool_choice {
            None | Some(ToolChoice::None) => None,
            Some(ToolChoice::Auto) => {
                Some(BedrockToolChoice::Auto(AutoToolChoice::builder().build()))
            }
            Some(ToolChoice::Required) => {
                Some(BedrockToolChoice::Any(AnyToolChoice::builder().build()))
            }
            Some(ToolChoice::Tool(name)) => Some(BedrockToolChoice::Tool(
                SpecificToolChoice::builder()
                    .name(name)
                    .build()
                    .map_err(|e| invalid(provider, e))?,
            )),
        };
        Some(
            ToolConfiguration::builder()
                .set_tools(Some(tools))
                .set_tool_choice(choice)
                .build()
                .map_err(|e| invalid(provider, e))?,
        )
    };

    Ok(ConverseParts {
        messages,
        system: req
            .system_prompt()
            .map(|s| vec![SystemContentBlock::Text(s)]),
        inference,
        tool_config,
    })
}

pub fn stop_reason_to_finish(reason: &StopReason) -> FinishReason {
    match reason {
        StopReason::MaxTokens | StopReason::ModelContextWindowExceeded => FinishReason::Length,
        StopReason::ToolUse => FinishReason::ToolCalls,
        StopReason::ContentFiltered | StopReason::GuardrailIntervened => {
            FinishReason::ContentFilter
        }
        _ => FinishReason::Stop,
    }
}

fn usage_from(u: &aws_sdk_bedrockruntime::types::TokenUsage) -> Usage {
    let to_u64 = |v: i32| v.max(0) as u64;
    Usage::new(
        to_u64(u.input_tokens())
            + u.cache_read_input_tokens().map_or(0, to_u64)
            + u.cache_write_input_tokens().map_or(0, to_u64),
        to_u64(u.output_tokens()),
    )
}

/// Classify a Bedrock error code (+ message) into a [`ProviderErrorKind`].
pub fn classify_bedrock_error(
    code: Option<&str>,
    message: Option<&str>,
    status: Option<u16>,
) -> ProviderErrorKind {
    let msg = message.unwrap_or_default().to_ascii_lowercase();
    // Event-stream exceptions use camelCase member names (`throttlingException`),
    // HTTP errors use shape names (`ThrottlingException`): compare case-insensitively.
    let code = code.unwrap_or_default().to_ascii_lowercase();
    match code.as_str() {
        "throttlingexception" | "servicequotaexceededexception" | "toomanyrequestsexception" => {
            ProviderErrorKind::RateLimited
        }
        "serviceunavailableexception" | "modelnotreadyexception" => ProviderErrorKind::Overloaded,
        "modeltimeoutexception" => ProviderErrorKind::Timeout,
        "internalserverexception" | "modelerrorexception" | "modelstreamerrorexception" => {
            ProviderErrorKind::ServerError
        }
        "resourcenotfoundexception" => ProviderErrorKind::ModelNotFound,
        "accessdeniedexception" | "unrecognizedclientexception" | "expiredtokenexception" => {
            ProviderErrorKind::Authentication
        }
        "validationexception"
            if msg.contains("model identifier is invalid")
                || msg.contains("end of its life")
                || msg.contains("model is not supported")
                || msg.contains("legacy") =>
        {
            ProviderErrorKind::ModelNotFound
        }
        "validationexception" => ProviderErrorKind::InvalidRequest,
        _ => match status {
            Some(429) => ProviderErrorKind::RateLimited,
            Some(503) => ProviderErrorKind::Overloaded,
            Some(404) => ProviderErrorKind::ModelNotFound,
            Some(400..=499) => ProviderErrorKind::InvalidRequest,
            _ => ProviderErrorKind::ServerError,
        },
    }
}

/// Event-stream exceptions are deserialized into typed variants whose error
/// metadata carries no code; recover it from the variant.
fn stream_error_code(e: &ConverseStreamOutputError) -> Option<&'static str> {
    Some(match e {
        ConverseStreamOutputError::ThrottlingException(_) => "ThrottlingException",
        ConverseStreamOutputError::ServiceUnavailableException(_) => "ServiceUnavailableException",
        ConverseStreamOutputError::InternalServerException(_) => "InternalServerException",
        ConverseStreamOutputError::ModelStreamErrorException(_) => "ModelStreamErrorException",
        ConverseStreamOutputError::ValidationException(_) => "ValidationException",
        _ => return None,
    })
}

fn map_sdk_error<E, R>(
    provider: &str,
    err: &SdkError<E, R>,
    status: Option<u16>,
    code_hint: Option<&str>,
) -> ProviderError
where
    E: ProvideErrorMetadata + std::error::Error + Send + Sync + 'static,
    R: Debug,
{
    match err {
        SdkError::ServiceError(ctx) => {
            let e = ctx.err();
            let code = e.code().or(code_hint);
            let kind = classify_bedrock_error(code, e.message(), status);
            let mut out = ProviderError::new(
                kind,
                provider,
                e.message()
                    .map(str::to_owned)
                    .unwrap_or_else(|| DisplayErrorContext(err).to_string()),
            );
            out.status = status;
            out.upstream_code = code.map(str::to_owned);
            out
        }
        SdkError::TimeoutError(_) => ProviderError::new(
            ProviderErrorKind::Timeout,
            provider,
            DisplayErrorContext(err).to_string(),
        ),
        SdkError::DispatchFailure(d) => {
            let kind = if d.is_timeout() {
                ProviderErrorKind::Timeout
            } else {
                ProviderErrorKind::Connection
            };
            ProviderError::new(kind, provider, DisplayErrorContext(err).to_string())
        }
        SdkError::ResponseError(_) => {
            ProviderError::protocol(provider, DisplayErrorContext(err).to_string())
        }
        SdkError::ConstructionFailure(_) => ProviderError::new(
            ProviderErrorKind::InvalidRequest,
            provider,
            DisplayErrorContext(err).to_string(),
        ),
        _ => ProviderError::new(
            ProviderErrorKind::ServerError,
            provider,
            DisplayErrorContext(err).to_string(),
        ),
    }
}

#[async_trait]
impl Provider for BedrockProvider {
    fn name(&self) -> &str {
        &self.name
    }

    fn system(&self) -> &'static str {
        "aws.bedrock"
    }

    async fn chat(&self, model: &str, req: &ChatRequest) -> Result<ChatResponse, ProviderError> {
        let parts = to_converse_parts(&self.name, req)?;
        let out = self
            .client
            .converse()
            .model_id(model)
            .set_messages(Some(parts.messages))
            .set_system(parts.system)
            .inference_config(parts.inference)
            .set_tool_config(parts.tool_config)
            .send()
            .await
            .map_err(|e| {
                let status = e.raw_response().map(|r| r.status().as_u16());
                map_sdk_error(&self.name, &e, status, None)
            })?;

        let Some(ConverseOutput::Message(message)) = out.output() else {
            return Err(ProviderError::protocol(
                &self.name,
                "Converse response has no message",
            ));
        };
        let mut text = String::new();
        let mut tool_calls = Vec::new();
        for block in message.content() {
            match block {
                ContentBlock::Text(t) => text.push_str(t),
                ContentBlock::ToolUse(t) => tool_calls.push(ToolCall {
                    id: t.tool_use_id().to_owned(),
                    name: t.name().to_owned(),
                    arguments: document_to_json(t.input()).to_string(),
                }),
                _ => {}
            }
        }
        Ok(ChatResponse {
            id: out
                .request_id()
                .map(|id| format!("bedrock-{id}"))
                .unwrap_or_else(|| format!("bedrock-{}", uuid::Uuid::new_v4())),
            model: model.to_owned(),
            content: (!text.is_empty()).then_some(text),
            tool_calls,
            finish_reason: stop_reason_to_finish(out.stop_reason()),
            usage: out.usage().map(usage_from).unwrap_or_default(),
        })
    }

    async fn chat_stream(
        &self,
        model: &str,
        req: &ChatRequest,
    ) -> Result<ChatStream, ProviderError> {
        let parts = to_converse_parts(&self.name, req)?;
        let mut out = self
            .client
            .converse_stream()
            .model_id(model)
            .set_messages(Some(parts.messages))
            .set_system(parts.system)
            .inference_config(parts.inference)
            .set_tool_config(parts.tool_config)
            .send()
            .await
            .map_err(|e| {
                let status = e.raw_response().map(|r| r.status().as_u16());
                map_sdk_error(&self.name, &e, status, None)
            })?;

        let name = self.name.clone();
        let stream = async_stream::stream! {
            // Bedrock content-block index -> OpenAI-style tool-call index.
            let mut tool_index: HashMap<i32, u32> = HashMap::new();
            loop {
                let event = match out.stream.recv().await {
                    Ok(Some(ev)) => ev,
                    Ok(None) => break,
                    Err(e) => {
                        let hint = e.as_service_error().and_then(stream_error_code);
                        yield Err(map_sdk_error(&name, &e, None, hint));
                        return;
                    }
                };
                match event {
                    ConverseStreamOutput::ContentBlockStart(ev) => {
                        if let Some(ContentBlockStart::ToolUse(start)) = ev.start() {
                            let idx = tool_index.len() as u32;
                            tool_index.insert(ev.content_block_index(), idx);
                            yield Ok(StreamEvent::ToolCallStart {
                                index: idx,
                                id: start.tool_use_id().to_owned(),
                                name: start.name().to_owned(),
                            });
                        }
                    }
                    ConverseStreamOutput::ContentBlockDelta(ev) => match ev.delta() {
                        Some(ContentBlockDelta::Text(t)) if !t.is_empty() => {
                            yield Ok(StreamEvent::TextDelta(t.clone()));
                        }
                        Some(ContentBlockDelta::ToolUse(d)) if !d.input().is_empty() => {
                            if let Some(&idx) = tool_index.get(&ev.content_block_index()) {
                                yield Ok(StreamEvent::ToolCallDelta { index: idx, arguments: d.input().to_owned() });
                            }
                        }
                        _ => {}
                    },
                    ConverseStreamOutput::MessageStop(ev) => {
                        yield Ok(StreamEvent::Finish(stop_reason_to_finish(ev.stop_reason())));
                    }
                    ConverseStreamOutput::Metadata(ev) => {
                        if let Some(u) = ev.usage() {
                            yield Ok(StreamEvent::Usage(usage_from(u)));
                        }
                    }
                    _ => {}
                }
            }
        };
        Ok(Box::pin(stream))
    }
}

pub fn json_to_document(v: &Value) -> Document {
    match v {
        Value::Null => Document::Null,
        Value::Bool(b) => Document::Bool(*b),
        Value::Number(n) => {
            if let Some(u) = n.as_u64() {
                Document::Number(Number::PosInt(u))
            } else if let Some(i) = n.as_i64() {
                Document::Number(Number::NegInt(i))
            } else {
                Document::Number(Number::Float(n.as_f64().unwrap_or_default()))
            }
        }
        Value::String(s) => Document::String(s.clone()),
        Value::Array(a) => Document::Array(a.iter().map(json_to_document).collect()),
        Value::Object(o) => Document::Object(
            o.iter()
                .map(|(k, v)| (k.clone(), json_to_document(v)))
                .collect(),
        ),
    }
}

pub fn document_to_json(d: &Document) -> Value {
    match d {
        Document::Null => Value::Null,
        Document::Bool(b) => Value::Bool(*b),
        Document::Number(Number::PosInt(u)) => Value::from(*u),
        Document::Number(Number::NegInt(i)) => Value::from(*i),
        Document::Number(Number::Float(f)) => {
            serde_json::Number::from_f64(*f).map_or(Value::Null, Value::Number)
        }
        Document::String(s) => Value::String(s.clone()),
        Document::Array(a) => Value::Array(a.iter().map(document_to_json).collect()),
        Document::Object(o) => Value::Object(
            o.iter()
                .map(|(k, v)| (k.clone(), document_to_json(v)))
                .collect(),
        ),
        #[allow(unreachable_patterns)]
        _ => Value::Null,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::canonical::{Message, ToolDefinition};
    use serde_json::json;

    #[test]
    fn document_round_trip() {
        let v = json!({"a": [1, -2, 1.5, "x", null, true], "b": {"c": {}}});
        assert_eq!(document_to_json(&json_to_document(&v)), v);
    }

    #[test]
    fn converse_parts_merge_roles_and_map_tools() {
        let mut req = ChatRequest::new(
            "m",
            vec![
                Message::system("sys"),
                Message::user("q"),
                Message {
                    role: Role::Assistant,
                    content: None,
                    tool_calls: vec![ToolCall {
                        id: "t1".into(),
                        name: "f".into(),
                        arguments: "{\"x\":1}".into(),
                    }],
                    tool_call_id: None,
                },
                Message::tool_result("t1", "ok"),
                Message::user("thanks"),
            ],
        );
        req.tools = vec![ToolDefinition {
            name: "f".into(),
            description: None,
            parameters: json!({"type": "object"}),
        }];
        req.tool_choice = Some(ToolChoice::Required);
        req.max_tokens = Some(256);
        let parts = to_converse_parts("b", &req).unwrap();
        assert_eq!(
            parts.messages.len(),
            3,
            "user, assistant, user(tool_result + text)"
        );
        assert_eq!(parts.messages[2].content().len(), 2);
        assert!(matches!(
            parts.messages[2].content()[0],
            ContentBlock::ToolResult(_)
        ));
        assert_eq!(parts.inference.max_tokens(), Some(256));
        let tc = parts.tool_config.unwrap();
        assert!(matches!(tc.tool_choice(), Some(BedrockToolChoice::Any(_))));
        assert!(parts.system.is_some());
    }

    #[test]
    fn error_classification() {
        use ProviderErrorKind::*;
        let c = |code, msg| classify_bedrock_error(Some(code), Some(msg), None);
        assert_eq!(c("ThrottlingException", "Too many requests"), RateLimited);
        assert_eq!(c("ServiceUnavailableException", "x"), Overloaded);
        assert_eq!(c("ModelTimeoutException", "x"), Timeout);
        assert_eq!(
            c(
                "ValidationException",
                "The provided model identifier is invalid."
            ),
            ModelNotFound
        );
        assert_eq!(
            c(
                "ResourceNotFoundException",
                "This model version has reached the end of its life."
            ),
            ModelNotFound
        );
        assert_eq!(
            c("ValidationException", "messages: field required"),
            InvalidRequest
        );
        assert_eq!(c("AccessDeniedException", "x"), Authentication);
    }
}
