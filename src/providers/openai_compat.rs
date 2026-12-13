//! OpenAI-compatible Chat Completions provider (OpenAI, vLLM, Ollama, LM Studio, ...).

use std::collections::BTreeMap;

use async_trait::async_trait;
use futures::StreamExt;
use reqwest::header::{AUTHORIZATION, HeaderMap, HeaderName, HeaderValue};

use super::sse::decode_stream;
use super::{Provider, read_error_body, transport_error};
use crate::canonical::{ChatRequest, ChatResponse, ChatStream};
use crate::error::{ProviderError, parse_retry_after};
use crate::wire::openai::{
    ChatCompletionChunk, ChatCompletionRequest, ChatCompletionResponse, ErrorEnvelope,
};

pub struct OpenAiCompatProvider {
    name: String,
    endpoint: String,
    headers: HeaderMap,
    http: reqwest::Client,
}

impl OpenAiCompatProvider {
    pub fn new(
        name: &str,
        base_url: &str,
        api_key: Option<String>,
        extra_headers: &BTreeMap<String, String>,
        http: reqwest::Client,
    ) -> anyhow::Result<Self> {
        let mut headers = HeaderMap::new();
        if let Some(key) = api_key {
            let mut v = HeaderValue::from_str(&format!("Bearer {key}"))?;
            v.set_sensitive(true);
            headers.insert(AUTHORIZATION, v);
        }
        for (k, v) in extra_headers {
            headers.insert(HeaderName::try_from(k.as_str())?, HeaderValue::from_str(v)?);
        }
        Ok(Self {
            name: name.to_owned(),
            endpoint: format!("{}/chat/completions", base_url.trim_end_matches('/')),
            headers,
            http,
        })
    }

    async fn send(
        &self,
        model: &str,
        req: &ChatRequest,
        stream: bool,
    ) -> Result<reqwest::Response, ProviderError> {
        let body = ChatCompletionRequest::from_canonical(model, req, stream);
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
            Ok(env) => (env.error.code_string(), env.error.message),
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

#[async_trait]
impl Provider for OpenAiCompatProvider {
    fn name(&self) -> &str {
        &self.name
    }

    fn system(&self) -> &'static str {
        "openai"
    }

    async fn chat(&self, model: &str, req: &ChatRequest) -> Result<ChatResponse, ProviderError> {
        let resp = self.send(model, req, false).await?;
        let wire: ChatCompletionResponse = resp.json().await.map_err(|e| {
            ProviderError::protocol(&self.name, format!("invalid response body: {e}"))
        })?;
        wire.into_canonical()
            .map_err(|e| ProviderError::protocol(&self.name, e))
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
            while let Some(ev) = events.next().await {
                let ev = match ev {
                    Ok(ev) => ev,
                    Err(e) => { yield Err(e); return; }
                };
                let data = ev.data.trim();
                if data == "[DONE]" {
                    return;
                }
                if data.is_empty() {
                    continue;
                }
                // Some servers report mid-stream failures as an error object.
                if let Ok(env) = serde_json::from_str::<ErrorEnvelope>(data) {
                    yield Err(ProviderError::from_http(&name, 500, env.error.code_string(), env.error.message, None));
                    return;
                }
                match serde_json::from_str::<ChatCompletionChunk>(data) {
                    Ok(chunk) => {
                        for e in chunk.into_events() {
                            yield Ok(e);
                        }
                    }
                    Err(e) => {
                        yield Err(ProviderError::protocol(&name, format!("invalid stream chunk: {e}")));
                        return;
                    }
                }
            }
        };
        Ok(Box::pin(stream))
    }
}
