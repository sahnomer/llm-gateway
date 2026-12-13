//! `POST /v1/chat/completions` (JSON and SSE).

use std::convert::Infallible;

use axum::body::Bytes;
use axum::extract::State;
use axum::http::{HeaderMap, HeaderName, HeaderValue};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use futures::StreamExt;
use serde_json::json;

use super::{REQUEST_ID_HEADER, bearer_token};
use crate::canonical::StreamEvent;
use crate::error::GatewayError;
use crate::gateway::{self, CallContext, ChatOutcome, EventStream, ResponseMeta};
use crate::state::AppState;
use crate::wire::openai::{ChatCompletionRequest, ChatCompletionResponse, ChunkEncoder};

fn request_id(headers: &HeaderMap) -> String {
    headers
        .get(REQUEST_ID_HEADER)
        .and_then(|v| v.to_str().ok())
        .filter(|v| !v.is_empty() && v.len() <= 128)
        .map(str::to_owned)
        .unwrap_or_else(|| uuid::Uuid::new_v4().to_string())
}

fn set_header(resp: &mut Response, name: &'static str, value: &str) {
    if let Ok(v) = HeaderValue::from_str(value) {
        resp.headers_mut().insert(HeaderName::from_static(name), v);
    }
}

fn with_meta(mut resp: Response, request_id: &str, meta: &ResponseMeta) -> Response {
    set_header(&mut resp, REQUEST_ID_HEADER, request_id);
    if let Some(p) = &meta.provider {
        set_header(&mut resp, "x-llm-gateway-provider", p);
    }
    if let Some(m) = &meta.model {
        set_header(&mut resp, "x-llm-gateway-model", m);
    }
    set_header(
        &mut resp,
        "x-llm-gateway-attempts",
        &meta.attempts.to_string(),
    );
    set_header(
        &mut resp,
        "x-llm-gateway-fallback",
        if meta.fallback { "true" } else { "false" },
    );
    set_header(&mut resp, "x-llm-gateway-cache", meta.cache.as_str());
    if let Some(w) = meta.budget_warning {
        set_header(&mut resp, "x-llm-gateway-budget-warning", w);
    }
    resp
}

fn error_response(err: GatewayError, request_id: &str) -> Response {
    let mut resp = err.into_response();
    set_header(&mut resp, REQUEST_ID_HEADER, request_id);
    resp
}

pub(super) async fn chat_completions(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let request_id = request_id(&headers);
    let runtime = state.runtime();

    let Some(key) = bearer_token(&headers).and_then(|t| runtime.authenticate(t)) else {
        let err = GatewayError::Unauthorized;
        gateway::record_rejection(&state, &request_id, None, "", &err);
        return error_response(err, &request_id);
    };

    let parsed = serde_json::from_slice::<ChatCompletionRequest>(&body)
        .map_err(|e| format!("invalid request body: {e}"))
        .and_then(ChatCompletionRequest::into_canonical);
    let req = match parsed {
        Ok(r) => r,
        Err(msg) => {
            let err = GatewayError::InvalidRequest(msg);
            gateway::record_rejection(&state, &request_id, Some(&key), "", &err);
            return error_response(err, &request_id);
        }
    };
    let include_usage = req.include_usage;
    drop(runtime);

    let ctx = CallContext {
        request_id: request_id.clone(),
        key,
    };
    match gateway::chat(&state, ctx, req).await {
        Ok(ChatOutcome::Complete { response, meta }) => {
            let body =
                ChatCompletionResponse::from_canonical(&response, chrono::Utc::now().timestamp());
            with_meta(axum::Json(body).into_response(), &request_id, &meta)
        }
        Ok(ChatOutcome::Stream { stream, meta }) => {
            let model = meta.model.clone().unwrap_or_default();
            let sse =
                Sse::new(sse_events(stream, model, include_usage)).keep_alive(KeepAlive::default());
            with_meta(sse.into_response(), &request_id, &meta)
        }
        Err(err) => error_response(err, &request_id),
    }
}

/// Encode canonical events as OpenAI `chat.completion.chunk` SSE frames.
fn sse_events(
    mut stream: EventStream,
    model: String,
    include_usage: bool,
) -> impl futures::Stream<Item = Result<Event, Infallible>> + Send {
    let id = format!("chatcmpl-{}", uuid::Uuid::new_v4().simple());
    let mut encoder = ChunkEncoder::new(id, model, chrono::Utc::now().timestamp());
    async_stream::stream! {
        let mut usage = None;
        while let Some(item) = stream.next().await {
            match item {
                Ok(StreamEvent::Usage(u)) => usage = Some(u),
                Ok(ev) => {
                    if let Some(chunk) = encoder.encode(&ev)
                        && let Ok(event) = Event::default().json_data(chunk)
                    {
                        yield Ok(event);
                    }
                }
                Err(e) => {
                    // Headers are already sent; report in-band like OpenAI does.
                    let body = json!({"error": {
                        "message": e.to_string(),
                        "type": "upstream_error",
                        "code": format!("upstream_stream_{}", e.kind.as_str()),
                        "source": "upstream",
                    }});
                    yield Ok(Event::default().data(body.to_string()));
                    break;
                }
            }
        }
        if include_usage
            && let Some(u) = usage
            && let Ok(event) = Event::default().json_data(encoder.usage_chunk(u))
        {
            yield Ok(event);
        }
        yield Ok(Event::default().data("[DONE]"));
    }
}
